"""End-to-end tests for Member A's Flask REST API endpoints."""

from pathlib import Path

from backend.api_a import create_app
from backend.meal_logging.meal_store import MealStore


def test_api_end_to_end_workflow(tmp_path: Path):
    store = MealStore(db_path=tmp_path / "api_test.db")
    app = create_app(meal_store=store)
    client = app.test_client()

    # 1. Health
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    # 2. Nutrition search & calculate
    search_resp = client.get("/api/v1/nutrition/search?q=chicken")
    assert search_resp.status_code == 200
    assert search_resp.get_json()["count"] >= 1

    calc_resp = client.post(
        "/api/v1/nutrition/calculate",
        json={"items": [{"food_name": "Tofu rice bowl", "grams": 380}]},
    )
    assert calc_resp.status_code == 200
    assert calc_resp.get_json()["totals"]["calories_kcal"] > 0

    # 3. Save meal -> List -> Weekly summary -> RAG context -> Delete
    save_resp = client.post(
        "/api/v1/meals",
        json={
            "user_id": "test_user",
            "meal_type": "lunch",
            "eaten_at": "2026-11-26T12:30:00",
            "items": [{"food_name": "Tofu rice bowl", "grams": 380}],
        },
    )
    assert save_resp.status_code == 201
    meal_id = save_resp.get_json()["id"]

    list_resp = client.get("/api/v1/meals?user_id=test_user&days=7")
    assert list_resp.status_code == 200
    assert list_resp.get_json()["count"] == 1

    weekly_resp = client.get("/api/v1/meals/weekly-summary?user_id=test_user&end_date=2026-11-26")
    assert weekly_resp.status_code == 200
    assert weekly_resp.get_json()["total_meals"] == 1

    rag_resp = client.get("/api/v1/meals/rag-context?user_id=test_user&end_date=2026-11-26")
    assert rag_resp.status_code == 200
    assert "Tofu rice bowl" in rag_resp.get_json()["food_log"]

    del_resp = client.delete(f"/api/v1/meals/{meal_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/v1/meals/{meal_id}").status_code == 404
