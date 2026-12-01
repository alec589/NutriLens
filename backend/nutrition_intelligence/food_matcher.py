"""Stage ② — typed text -> BERT sentence embedding -> closest standard food.

Uses the same sentence-transformers model as the RAG retriever. If it is not
installed, falls back to the NutritionDB string matching so the app still works.
"""

from threading import Lock
from typing import List, Optional

from backend.nutrition_intelligence.embedding import get_model
from backend.nutrition_data.nutrition_db import NutritionDB, get_nutrition_db
from backend.nutrition_data.schemas import FoodNutritionEntry

MIN_SCORE = 0.75  # cosine similarity below this = "no standard food matches"

_lock = Lock()
_index = None  # (model, texts, entries, embeddings)


def _build_index(db: NutritionDB):
    model = get_model()
    texts: List[str] = []
    entries: List[FoodNutritionEntry] = []
    for entry in db.list_all():
        for text in {entry.name_en, entry.key.replace("_", " "), *entry.aliases}:
            texts.append(text)
            entries.append(entry)
    embeddings = model.encode(texts, normalize_embeddings=True)
    return model, texts, entries, embeddings


def match_food(text: str, db: Optional[NutritionDB] = None) -> dict:
    """Return {"entry": FoodNutritionEntry|None, "score": float, "method": "bert"|"string"}."""
    global _index
    db = db or get_nutrition_db()
    try:
        with _lock:
            if _index is None:
                _index = _build_index(db)
            model, texts, entries, embeddings = _index
        query = model.encode([text], normalize_embeddings=True)[0]
        scores = embeddings @ query
        best = int(scores.argmax())
        score = float(scores[best])
        return {"entry": entries[best] if score >= MIN_SCORE else None, "score": round(score, 3), "method": "bert"}
    except ImportError:
        entry, how = db.get_food_with_match(text)
        return {"entry": entry, "score": 1.0 if how in {"key", "exact_en", "alias"} else 0.7, "method": "string"}
