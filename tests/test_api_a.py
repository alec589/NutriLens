"""End-to-end tests for Member A's Flask REST API endpoints."""

from backend.api_a import create_app


def test_api_end_to_end_workflow():
    app = create_app()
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
