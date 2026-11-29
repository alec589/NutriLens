"""Pipeline tests: CNN classifier, text matcher, LLM estimate parsing, and the two analyze routes (LLM mocked)."""

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from backend import pipeline
from backend.api_a import create_app
from backend.food_recognition.classifier import FoodClassifier, get_classifier
from backend.nutrition_intelligence import estimator
from backend.nutrition_intelligence.llm import MissingOpenAIKey

LLM_JSON = json.dumps({
    "dish_name": "Tofu rice bowl",
    "items": [
        {"name": "rice", "grams": 150, "calories_kcal": 195, "protein_g": 4, "carbs_g": 42, "fat_g": 0.4},
        {"name": "tofu", "grams": 100, "calories_kcal": 144, "protein_g": 15, "carbs_g": 3, "fat_g": 9},
        {"name": "bad", "grams": -5},
    ],
    "notes": "assumed one bowl",
})


def _jpeg() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (320, 240), (200, 150, 90)).save(out, format="JPEG")
    return out.getvalue()


def test_classifier_returns_distinct_ranked_names():
    preds = get_classifier().classify(_jpeg(), top_k=3)
    assert len(preds) == 3
    assert len({p.name.casefold() for p in preds}) == 3
    assert [p.confidence for p in preds] == sorted((p.confidence for p in preds), reverse=True)


def test_parse_estimate_sums_totals_and_drops_bad_items():
    result = estimator.parse_estimate("```json\n" + LLM_JSON + "\n```")
    assert [i["name"] for i in result["items"]] == ["rice", "tofu"]
    assert result["totals"]["calories_kcal"] == 339.0
    assert result["totals"]["grams"] == 250.0


def test_parse_estimate_rejects_garbage():
    with pytest.raises(ValueError):
        estimator.parse_estimate('{"no_items": true}')


def test_analyze_photo_keeps_cnn_result_when_llm_unavailable(monkeypatch):
    def no_key(_):
        raise MissingOpenAIKey("Set OPENAI_API_KEY before starting Flask.")

    monkeypatch.setattr(estimator, "generate_response", no_key)
    result = pipeline.analyze_photo(_jpeg())
    assert result["candidates"] and result["estimate"] is None
    assert "OPENAI_API_KEY" in result["estimate_error"]


def test_photo_route_with_mock_llm_and_dish_override(monkeypatch):
    seen = {}

    def fake(prompt):
        seen["prompt"] = prompt
        return LLM_JSON

    monkeypatch.setattr(estimator, "generate_response", fake)
    client = create_app().test_client()
    resp = client.post("/api/v1/analyze/photo", data={"image": (io.BytesIO(_jpeg()), "meal.jpg"), "dish": "Tofu rice bowl"})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["chosen"] == "Tofu rice bowl"
    assert body["estimate"]["totals"]["calories_kcal"] == 339.0
    assert "Dish: Tofu rice bowl" in seen["prompt"][0]["content"][0]["text"]


def test_text_route_matches_standard_food_and_passes_reference(monkeypatch):
    seen = {}
    monkeypatch.setattr(estimator, "generate_response", lambda p: seen.setdefault("p", p) and LLM_JSON)
    client = create_app().test_client()
    body = client.post("/api/v1/analyze/text", json={"text": "pulled pork sandwich", "grams": 200}).get_json()
    assert body["match"]["name"].lower().startswith("pulled pork")
    assert "per 100 g" in seen["p"][0]["content"]
    assert "200" in seen["p"][0]["content"]


def test_text_route_validation():
    client = create_app().test_client()
    assert client.post("/api/v1/analyze/text", json={"text": ""}).status_code == 400
    assert client.post("/api/v1/analyze/text", json={"text": "rice", "grams": -1}).status_code == 400


def test_save_estimate_to_meal_log(tmp_path):
    from backend.meal_logging.meal_store import MealStore

    app = create_app(meal_store=MealStore(db_path=tmp_path / "t.db"))
    client = app.test_client()
    estimate = estimator.parse_estimate(LLM_JSON)
    resp = client.post("/api/v1/meals/from-estimate", json={"estimate": estimate, "meal_type": "dinner", "user_id": "u1"})
    assert resp.status_code == 201
    assert resp.get_json()["totals"]["calories_kcal"] == 339.0
    log = client.get("/api/v1/meals/rag-context?user_id=u1").get_json()["food_log"]
    assert "rice" in log and "339" in log


def test_from_estimate_rejects_bad_input(tmp_path):
    from backend.meal_logging.meal_store import MealStore

    client = create_app(meal_store=MealStore(db_path=tmp_path / "t.db")).test_client()
    assert client.post("/api/v1/meals/from-estimate", json={"estimate": "nope"}).status_code == 400
    assert client.post("/api/v1/meals/from-estimate", json={"estimate": {"items": []}}).status_code == 400


def test_no_wildcard_cors():
    resp = create_app().test_client().get("/api/v1/health")
    assert "Access-Control-Allow-Origin" not in resp.headers


def test_text_route_rejects_non_food_match_threshold():
    from backend.nutrition_intelligence.food_matcher import match_food

    assert match_food("xyzzy")["entry"] is None
