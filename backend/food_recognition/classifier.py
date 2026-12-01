"""Stage ① — photo -> CNN -> top-K dish names.

This is the ONLY entry point the web app uses for image classification.
It deliberately knows nothing about nutrition: the CNN only answers
"what dish is this?". Portions and calories are estimated later by the LLM.

Model: CWFood-309 MobileNetV2 (309 Chinese + Western dishes) -> weights/cwfood309/
"""

from dataclasses import dataclass
from threading import Lock
from typing import Callable, List, Optional

from backend.food_recognition.preprocessing import ImageInput

# Below this top-1 probability the UI tells the user the CNN is unsure.
LOW_CONFIDENCE = 0.35


@dataclass(frozen=True)
class Prediction:
    name: str
    confidence: float


class ClassifierUnavailable(RuntimeError):
    """No CNN weights/dependencies could be loaded."""


def _load_cwfood309():
    """Return (model_name, probs_fn, labels) for the 309-class model."""
    import numpy as np
    import torch
    from torch.nn.functional import interpolate

    from backend.food_recognition.cwfood309 import ASSET_DIR, MODEL_NAME, MobileNetV2
    import json

    labels = [label.replace("_", " ").strip() for label in json.loads((ASSET_DIR / "labels.json").read_text("utf-8"))]
    model = MobileNetV2(len(labels))
    model.load_state_dict(torch.load(ASSET_DIR / "model.pth", map_location="cpu", weights_only=True))
    model.eval()

    from backend.food_recognition.preprocessing import load_pil_image

    @torch.inference_mode()
    def probs(image: ImageInput):
        # Same preprocessing as the original CWFood repo: RGB, squash to 224x224, scale to [0,1], no mean/std.
        pixels = torch.from_numpy(np.array(load_pil_image(image))).permute(2, 0, 1).unsqueeze(0).float()
        pixels = interpolate(pixels, size=(224, 224), mode="bilinear", align_corners=False).round() / 255
        return model(pixels).softmax(dim=1)[0].numpy()

    return MODEL_NAME, probs, labels


class FoodClassifier:
    def __init__(self, loaders: Optional[List[Callable]] = None):
        errors = []
        for loader in loaders or [_load_cwfood309]:
            try:
                self.model_name, self._probs, self._labels = loader()
                return
            except (ImportError, FileNotFoundError, OSError) as error:
                errors.append(f"{loader.__name__}: {error}")
        raise ClassifierUnavailable("No CNN model could be loaded. " + " | ".join(errors))

    def classify(self, image: ImageInput, top_k: int = 3) -> List[Prediction]:
        """Return up to top_k distinct dish names, most likely first."""
        probs = self._probs(image)
        results: List[Prediction] = []
        seen = set()
        for index in probs.argsort()[::-1]:
            name = self._labels[int(index)]
            if name.casefold() in seen:  # CWFood has a few duplicate labels
                continue
            seen.add(name.casefold())
            results.append(Prediction(name, round(float(probs[index]), 4)))
            if len(results) == top_k:
                break
        return results


_classifier: Optional[FoodClassifier] = None
_lock = Lock()


def get_classifier() -> FoodClassifier:
    """Lazily create the shared classifier (first call loads weights)."""
    global _classifier
    with _lock:
        if _classifier is None:
            _classifier = FoodClassifier()
        return _classifier
