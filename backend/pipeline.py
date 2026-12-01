"""NutriLens pipeline: upload a meal photo (CNN identifies) or type a food name (BERT matches)
to get a nutrition estimate (LLM estimates).
"""

from typing import Optional

from backend.food_recognition.classifier import LOW_CONFIDENCE, get_classifier
from backend.nutrition_intelligence.estimator import estimate_meal
from backend.nutrition_intelligence.food_matcher import match_food
from backend.nutrition_intelligence.llm import MissingOpenAIKey


# when LLM estimate portion and calorie, if any error, return the error message instead of crashing
# CNN / BERT result can still be shown
def _safe_estimate(**kwargs):
    try:
        return {"estimate": estimate_meal(**kwargs), "estimate_error": None}
    except MissingOpenAIKey as error:
        return {"estimate": None, "estimate_error": str(error)}
    except ImportError:
        return {"estimate": None, "estimate_error": "Install the OpenAI package (pip install openai)."}
    except Exception:
        return {"estimate": None, "estimate_error": "The LLM could not estimate this meal. Try again."}


#CNN identify dish, then LLM estimates the meal; 
# `dish` is the candidate the user clicked to replace the CNN's top-1 guess（the CNN guess is just a hint）
def analyze_photo(image_bytes: bytes, dish: Optional[str] = None, top_k: int = 3):
    candidates = [{"name": p.name, "confidence": p.confidence} for p in get_classifier().classify(image_bytes, top_k)]
    chosen = (dish or "").strip()
    return {
        "model": get_classifier().model_name,
        "candidates": candidates,
        "chosen": chosen,
        "low_confidence": not chosen and candidates[0]["confidence"] < LOW_CONFIDENCE,
        **_safe_estimate(dish=chosen or None, cnn_candidates=candidates, photo=image_bytes),
    }

# BERT matches food name to afood, then LLM estimates the meal
def analyze_text(text: str, grams: Optional[float] = None):
    
    match = match_food(text)
    entry = match["entry"]
    reference = entry.model_dump() if entry else None
    return {
        "match": {"name": entry.name_en, "score": match["score"], "method": match["method"]} if entry else None,
        **_safe_estimate(dish=text, reference=reference, grams=grams),
    }
