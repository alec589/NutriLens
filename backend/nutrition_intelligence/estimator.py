"""Stage ③ — LLM estimates portion size and calories.

One function, `estimate_meal`, serves both input paths:
  photo: CNN dish candidates + the photo itself  -> LLM
  text : BERT-matched standard food (+ DB reference values) -> LLM
Totals are summed here in Python, never trusted from the LLM.
"""

import base64
import io
import math
from typing import List, Optional

from PIL import Image

from backend.food_recognition.preprocessing import load_pil_image
from backend.nutrition_intelligence.llm import generate_response, parse_json_reply

NUTRIENTS = ("calories_kcal", "protein_g", "carbs_g", "fat_g")

PROMPT = """You are NutriLens's nutrition estimator.
{context}
Estimate the portion size (grams) and nutrition of everything that is eaten.
- Break a mixed dish into at most 8 main components (e.g. rice, tofu, broccoli).
- Use realistic portions; do not invent hidden ingredients.
- If the CNN hints contradict the photo, trust the photo.
Return ONLY JSON, no Markdown:
{{"dish_name": "...", "items": [{{"name": "...", "grams": 0, "calories_kcal": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0}}], "notes": "one short sentence about assumptions"}}
Return an empty items list if no food is present."""


def photo_to_data_url(image_bytes: bytes) -> str:
    photo = load_pil_image(image_bytes)
    photo.thumbnail((1024, 1024))
    out = io.BytesIO()
    photo.save(out, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _number(value, upper: float) -> Optional[float]:
    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= upper:
        return float(value)
    return None


def parse_estimate(answer: str) -> dict:
    """Validate the LLM JSON and add totals. Raises ValueError on unusable output."""
    return clean_estimate(parse_json_reply(answer))


def clean_estimate(data) -> dict:
    """Validate an estimate dict (from the LLM or from the browser) and recompute totals."""
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("LLM response has no items list")

    items = []
    for raw in data["items"][:8]:
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not raw["name"].strip():
            continue
        grams = _number(raw.get("grams"), 5000)
        if not grams:
            continue
        item = {"name": raw["name"].strip()[:100], "grams": round(grams, 1)}
        for key in NUTRIENTS:
            item[key] = round(_number(raw.get(key), 10000) or 0.0, 1)
        items.append(item)

    totals = {key: round(sum(item[key] for item in items), 1) for key in NUTRIENTS}
    totals["grams"] = round(sum(item["grams"] for item in items), 1)
    name = data.get("dish_name")
    notes = data.get("notes")
    return {
        "dish_name": name.strip()[:200] if isinstance(name, str) else "",
        "items": items,
        "totals": totals,
        "notes": notes.strip()[:500] if isinstance(notes, str) else "",
    }


def estimate_meal(
    *,
    dish: Optional[str],
    cnn_candidates: Optional[List[dict]] = None,
    photo: Optional[bytes] = None,
    reference: Optional[dict] = None,
    grams: Optional[float] = None,
) -> dict:
    """Ask the LLM for portion + calories.

    dish:           the dish name to estimate (CNN top-1 / user-chosen / typed text)
    cnn_candidates: [{"name","confidence"}] shown to the LLM as hints (photo path)
    photo:          raw image bytes (photo path)
    reference:      standard-food DB entry as dict (text path): grounds the numbers
    grams:          portion the user typed, if any
    """
    lines = [f"Dish: {dish}"] if dish else ["Identify the dish yourself from the photo."]
    if cnn_candidates:
        hints = ", ".join(f"{c['name']} ({c['confidence']:.0%})" for c in cnn_candidates)
        lines.append(f"CNN image-classifier hints (may be wrong): {hints}")
    if reference:
        per = reference["per_100g"]
        lines.append(
            f"Closest standard food: {reference['name_en']}, default serving {reference['default_serving_g']} g, "
            f"per 100 g: {per['calories_kcal']} kcal, {per['protein_g']} g protein, "
            f"{per['carbs_g']} g carbs, {per['fat_g']} g fat. Use these values when they fit."
        )
    lines.append(f"The user states the portion is {grams} g." if grams else "The user did not state a portion; estimate a typical one.")

    text = PROMPT.format(context="\n".join(lines))
    if photo is not None:
        content = [{"type": "input_text", "text": text}, {"type": "input_image", "image_url": photo_to_data_url(photo)}]
    else:
        content = text
    return parse_estimate(generate_response([{"role": "user", "content": content}]))

