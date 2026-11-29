"""Inference for the original 309-class CWFood MobileNetV2 checkpoint."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import interpolate

from backend.food_recognition.preprocessing import ImageInput, load_pil_image
from backend.meal_logging.nutrition_db import NutritionDB
from backend.meal_logging.schemas import RecognitionCandidate, RecognitionResponse


ASSET_DIR = Path(__file__).resolve().parent / "weights" / "cwfood309"
MODEL_NAME = "MobileNetV2 · 309 food classes"
BACKEND_NAME = "torch_cwfood309"


def conv_block(in_channels, out_channels, kernel, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super().__init__()
        hidden = in_channels * expansion
        self.residual = stride == 1 and in_channels == out_channels
        # This checkpoint includes the expansion convolution even in the first block.
        self.conv = nn.Sequential(
            *conv_block(in_channels, hidden, 1),
            *conv_block(hidden, hidden, 3, stride, groups=hidden),
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, features):
        transformed = self.conv(features)
        return features + transformed if self.residual else transformed


class MobileNetV2(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        layers = [conv_block(3, 32, 3, stride=2)]
        in_channels = 32
        for expansion, out_channels, count, stride in (
            (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
            (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1),
        ):
            for index in range(count):
                layers.append(InvertedResidual(in_channels, out_channels, stride if index == 0 else 1, expansion))
                in_channels = out_channels
        self.features = nn.Sequential(*layers, conv_block(in_channels, 1280, 1), nn.AvgPool2d(7))
        self.classifier = nn.Sequential(nn.Dropout(), nn.Linear(1280, num_classes))

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1))


class CWFoodRecognizer:
    def __init__(self, db: NutritionDB, asset_dir: Path = ASSET_DIR):
        self.labels = json.loads((asset_dir / "labels.json").read_text(encoding="utf-8"))
        if len(self.labels) != 309:
            raise ValueError("Expected 309 CWFood labels.")
        self.db = db
        self.model = MobileNetV2(len(self.labels))
        weights = torch.load(asset_dir / "model.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval()

    @torch.inference_mode()
    def recognize(self, image_input: ImageInput, top_k: int) -> RecognitionResponse:
        started = perf_counter()
        top_k = max(1, min(top_k, len(self.labels)))
        photo = load_pil_image(image_input)
        pixels = torch.from_numpy(np.array(photo)).permute(2, 0, 1).unsqueeze(0).float()
        pixels = interpolate(pixels, size=(224, 224), mode="bilinear", align_corners=False).round() / 255
        probabilities = self.model(pixels).softmax(dim=1)[0]
        candidates = []
        seen = set()
        for index in probabilities.argsort(descending=True).tolist():
            label = self.labels[index]
            name = label.replace("_", " ").strip()
            entry, match = self.db.get_food_with_match(name)
            if match in {"fuzzy", "substring"}:
                entry = None
            key = entry.key if entry else name.casefold().replace(" ", "_")
            if key in seen:
                continue
            seen.add(key)
            serving = entry.default_serving_g if entry else None
            candidates.append(RecognitionCandidate(
                class_id=index,
                dish_key=key,
                name_en=name,
                category=entry.category if entry else "unmapped",
                confidence=round(probabilities[index].item(), 4),
                default_portion_g=serving,
                nutrition_per_100g=entry.per_100g if entry else None,
                nutrition_default_serving=self.db.calculate_meal(
                    [{"food_name": key, "grams": serving}]
                ).totals if entry else None,
            ))
            if len(candidates) == top_k:
                break
        return RecognitionResponse(
            model_name=MODEL_NAME,
            backend=BACKEND_NAME,
            top_k=top_k,
            inference_time_ms=round((perf_counter() - started) * 1000, 2),
            candidates=candidates,
        )
