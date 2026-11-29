"""The NutriLens pipeline in one place.

  photo:  ① CNN classify  ──────────────► ③ LLM portion + calories ─┐
  text :  ② BERT match to standard food ─► ③ LLM portion + calories ─┤
                                                                     ▼
          ③ LLM meal advice (recommendations API) ─► ④ diffusion meal image

Stage ③-advice and ④ already live in nutrition_intelligence/rag_pipeline.py and
meal_generation/diffusion.py; the web app calls them via /api/v1/recommendations
and /api/v1/meal-image. This file wires up the first three stages.
"""

from typing import Optional

from backend.food_recognition.classifier import LOW_CONFIDENCE, get_classifier
from backend.nutrition_intelligence.estimator import estimate_meal
from backend.nutrition_intelligence.food_matcher import match_food
from backend.nutrition_intelligence.llm import MissingOpenAIKey


def _safe_estimate(**kwargs) -> dict:
    """Run stage ③; never let an LLM problem hide the CNN / BERT result."""
    try:
        return {"estimate": estimate_meal(**kwargs), "estimate_error": None}
    except MissingOpenAIKey as error:
        return {"estimate": None, "estimate_error": str(error)}
    except ImportError:
        return {"estimate": None, "estimate_error": "Install the OpenAI package (pip install openai)."}
    except Exception:
        return {"estimate": None, "estimate_error": "The LLM could not estimate this meal. Try again."}


def analyze_photo(image_bytes: bytes, dish: Optional[str] = None, top_k: int = 3) -> dict:
    """① CNN -> ③ LLM. `dish` lets the user override the CNN's top-1 guess."""
    candidates = [{"name": p.name, "confidence": p.confidence} for p in get_classifier().classify(image_bytes, top_k)]
    chosen = (dish or "").strip()  # only set when the user picked/typed a dish; the CNN guess is just a hint
    return {
        "model": get_classifier().model_name,
        "candidates": candidates,
        "chosen": chosen,
        "low_confidence": not chosen and candidates[0]["confidence"] < LOW_CONFIDENCE,
        **_safe_estimate(dish=chosen or None, cnn_candidates=candidates, photo=image_bytes),
    }


def analyze_text(text: str, grams: Optional[float] = None) -> dict:
    """② BERT match -> ③ LLM."""
    match = match_food(text)
    entry = match["entry"]
    reference = entry.model_dump() if entry else None
    return {
        "match": {"name": entry.name_en, "score": match["score"], "method": match["method"]} if entry else None,
        **_safe_estimate(dish=text, reference=reference, grams=grams),
    }
