"""Inference for the team's fine-tuned 24-class MobileNetV2 (fallback model used by classifier.py)."""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from backend.food_recognition.labels import NUM_CLASSES
from backend.food_recognition.preprocessing import ImageInput, load_pil_image

DEFAULT_TORCH_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "mobilenet_v2_food.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_mobilenet_v2_classifier(num_classes: int = NUM_CLASSES) -> nn.Module:
    """MobileNetV2 with the custom food classification head."""
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(model.classifier[1].in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.20),
        nn.Linear(256, num_classes),
    )
    return model


class TorchFoodCNN:
    MODEL_NAME = "NutriLens-MobileNetV2-Food101"

    def __init__(self, weights_path: Path = DEFAULT_TORCH_WEIGHTS_PATH, device: Optional[str] = None):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"PyTorch CNN weights not found: {self.weights_path}")
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
        self.model = build_mobilenet_v2_classifier(self.num_classes)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()
        self.transform = get_inference_transform()

    @torch.inference_mode()
    def predict_proba(self, image_input: ImageInput) -> np.ndarray:
        """Class probabilities of shape (1, num_classes)."""
        tensor = self.transform(load_pil_image(image_input)).unsqueeze(0).to(self.device)
        return torch.softmax(self.model(tensor), dim=1).cpu().numpy()
