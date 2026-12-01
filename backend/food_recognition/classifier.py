"""use a CNN to return the top K dish names from a photo"""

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


# prepare model
def _load_cwfood309():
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
        # prepare the photo as a 224 x 224 RGB image with pixel values from 0 to 1.
        pixels = torch.from_numpy(np.array(load_pil_image(image))).permute(2, 0, 1).unsqueeze(0).float()
        pixels = interpolate(pixels, size=(224, 224), mode="bilinear", align_corners=False).round() / 255
        # get one probability for each dish class.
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
    
    #get the top dish predictions without repeating names
    def classify(self, image: ImageInput, top_k: int = 3) -> List[Prediction]:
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
