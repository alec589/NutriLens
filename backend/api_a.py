"""Flask REST API for NutriLens Member A (Food Recognition, Nutrition Lookup & Meal Logging)."""

import io
import os
from pathlib import Path
from threading import Lock
from typing import Optional

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image
from pydantic import ValidationError

from backend.food_recognition.classifier import ClassifierUnavailable
from backend.food_recognition.preprocessing import load_pil_image
from backend.meal_logging.meal_store import MealStore, get_meal_store
from backend.meal_logging.nutrition_db import NutritionDB, get_nutrition_db
from backend.meal_logging.schemas import ConfirmedFoodItemInput, SaveMealRequest, UpdateMealRequest
from backend.nutrition_intelligence.llm import MissingOpenAIKey, generate_response
from backend.nutrition_intelligence.estimator import clean_estimate
from backend.pipeline import analyze_photo, analyze_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BadRequest(ValueError):
    """A request problem whose message is safe to show to the client."""


def create_app(
    nutrition_db: Optional[NutritionDB] = None,
    meal_store: Optional[MealStore] = None,
) -> Flask:
    """Create and configure the Member A Flask application."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.config["JSON_AS_ASCII"] = False

    db = nutrition_db or get_nutrition_db()
    store = meal_store or get_meal_store()
    image_model = None
    image_lock = Lock()

    @app.errorhandler(ValidationError)
    def _handle_validation_error(err: ValidationError):
        return jsonify({"error": "validation_error", "details": err.errors()}), 400

    @app.errorhandler(ValueError)
    def _handle_value_error(err: ValueError):
        if isinstance(err, BadRequest):
            return jsonify({"error": "bad_request", "message": str(err)}), 400
        app.logger.warning("Rejected request: %s", err)
        return jsonify({"error": "bad_request", "message": "Invalid request."}), 400

    @app.get("/")
    def homepage():
        return render_template("index.html")

    @app.get("/assets/tofu-rice-bowl.webp")
    def hero_photo():
        return send_file(PROJECT_ROOT / "assets" / "tofu-rice-bowl.webp", mimetype="image/webp")

    @app.post("/api/v1/recommendations")
    def recommend_meal():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise BadRequest("A JSON object is required.")
        question = payload.get("question")
        food_log = payload.get("food_log", "")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1500:
            raise BadRequest("Enter a question between 1 and 1500 characters.")
        if not isinstance(food_log, str) or len(food_log) > 6000:
            raise BadRequest("Keep the food log under 6000 characters.")
        try:
            from backend.nutrition_intelligence.rag_pipeline import run_rag

            return jsonify(run_rag(question.strip(), food_log.strip()))
        except MissingOpenAIKey as error:
            return jsonify(message=str(error)), 503
        except ImportError:
            app.logger.exception("Recommendation dependencies unavailable")
            return jsonify(message="Install the recommendation dependencies listed in the README."), 503
        except Exception:
            app.logger.exception("Meal recommendation failed")
            return jsonify(message="Could not generate a recommendation. Try again."), 502

    @app.post("/api/v1/coach")
    def coach():
        payload = request.get_json(silent=True)
        messages = payload.get("messages") if isinstance(payload, dict) else None
        if not isinstance(messages, list) or not 1 <= len(messages) <= 11 or len(messages) % 2 == 0:
            raise BadRequest("Send a question with up to five previous turns.")

        meal = payload.get("meal", "")
        if not isinstance(meal, str) or len(meal) > 2000:
            raise BadRequest("Keep the meal description under 2000 characters.")
        instructions = (
            "You are NutriLens's nutrition coach. Respond in the user's language. "
            "Answer questions about meals and dietary habits using the conversation. "
            "Ask for missing ingredients or portions when needed. "
            "Do not invent measured quantities or present guesses as database results."
        )
        if meal.strip():
            instructions += (
                "\n\nThe meal the user just analysed (from their photo or description): "
                + meal.strip()
                + "\nUse it when they ask about 'this meal' or 'what I just ate'."
            )
        conversation = [{
            "role": "developer",
            "content": instructions,
        }]
        for index, message in enumerate(messages):
            role = "user" if index % 2 == 0 else "assistant"
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not 1 <= len(content.strip()) <= 4000:
                raise BadRequest("Keep each conversation message between 1 and 4000 characters.")
            conversation.append({"role": role, "content": content.strip()})

        try:
            answer = generate_response(conversation).strip()
            if not answer:
                raise RuntimeError("Empty coach response")
            return jsonify(answer=answer)
        except MissingOpenAIKey as error:
            return jsonify(message=str(error)), 503
        except ImportError:
            return jsonify(message="Install the OpenAI package in the Flask Python environment."), 503
        except Exception:
            app.logger.exception("Nutrition coach failed")
            return jsonify(message="Could not answer your question. Try again."), 502

    # ── Pipeline stages ①②③ (see backend/pipeline.py) ────────────────────────
    @app.post("/api/v1/analyze/photo")
    def analyze_photo_route():
        """① CNN classify -> ③ LLM portion + calories. Form field `image`; optional `dish` overrides the CNN guess."""
        upload = request.files.get("image")
        if upload is None:
            raise BadRequest("Upload a meal photo.")
        limit = 10 * 1024 * 1024
        raw = upload.stream.read(limit + 1)
        if len(raw) > limit:
            return jsonify(message="Choose a photo under 10 MB."), 413
        try:
            load_pil_image(raw)
        except (OSError, Image.DecompressionBombError):
            raise BadRequest("Choose a readable meal photo.") from None
        try:
            return jsonify(analyze_photo(raw, dish=request.form.get("dish")))
        except ClassifierUnavailable as error:
            app.logger.error("%s", error)
            return jsonify(message="No CNN model is available. See the README to set one up."), 503

    @app.post("/api/v1/analyze/text")
    def analyze_text_route():
        """② BERT match -> ③ LLM portion + calories. JSON: {"text": "...", "grams": 120 (optional)}."""
        payload = request.get_json(silent=True)
        text = payload.get("text") if isinstance(payload, dict) else None
        grams = payload.get("grams") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 150:
            raise BadRequest("Enter what you ate (1-150 characters).")
        if grams is not None and (type(grams) not in (int, float) or not 0 < grams <= 5000):
            raise BadRequest("Portion must be between 0 and 5000 grams.")
        return jsonify(analyze_text(text.strip(), grams))

    @app.post("/api/v1/meal-image")
    def meal_image():
        nonlocal image_model
        payload = request.get_json(silent=True)
        prompt = payload.get("image_prompt") if isinstance(payload, dict) else None
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 3000:
            raise BadRequest("Provide an image description between 1 and 3000 characters.")

        try:
            from backend.meal_generation import diffusion

            with image_lock:
                if image_model is None:
                    image_model = diffusion.load_image_model()
                try:
                    image = diffusion.generate_meal_image(prompt.strip(), image_model)
                finally:
                    if not diffusion.keep_model_loaded():  # small-RAM machines: free the ~6 GB right away
                        image_model = None
                        diffusion.release_memory()
            output = io.BytesIO()
            image.save(output, format="PNG")
            output.seek(0)
            return send_file(output, mimetype="image/png", max_age=0)
        except ImportError:
            app.logger.exception("Image generation dependencies unavailable")
            return jsonify(message="Install the image generation dependencies listed in the README."), 503
        except Exception:
            app.logger.exception("Meal image generation failed")
            return jsonify(message="Could not generate the meal image. Try again."), 502

    @app.get("/api/v1/nutrition/catalog")
    def nutrition_catalog():
        return jsonify([
            {"key": entry.key, "name_en": entry.name_en, "default_serving_g": entry.default_serving_g}
            for entry in db.list_all()
        ])

    @app.route("/api/v1/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "service": "nutrilens-member-a",
                "nutrition_entries": len(db.list_all()),
                "db_path": str(store.db_path),
            }
        )

    @app.route("/api/v1/nutrition/search", methods=["GET"])
    def nutrition_search():
        query = request.args.get("q", "")
        limit_raw = request.args.get("limit", "10")
        try:
            limit = max(1, min(int(limit_raw), 100))
        except ValueError:
            return jsonify({"error": "bad_request", "message": "limit must be an integer"}), 400
        matches = [entry.model_dump() for entry in db.search(query, limit=limit)]
        return jsonify({"query": query, "count": len(matches), "results": matches})

    @app.route("/api/v1/nutrition/foods/<path:food_name>", methods=["GET"])
    def nutrition_get_food(food_name: str):
        entry = db.get_food(food_name)
        if entry is None:
            return jsonify({"error": "not_found", "message": f"Food not found: {food_name}"}), 404
        return jsonify(entry.model_dump())

    @app.route("/api/v1/nutrition/calculate", methods=["POST"])
    def nutrition_calculate():
        payload = request.get_json(silent=True) or {}
        raw_items = payload.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            return jsonify({"error": "bad_request", "message": "'items' must be a non-empty list"}), 400
        parsed_items = [ConfirmedFoodItemInput(**item) for item in raw_items]
        result = db.calculate_meal(parsed_items, exact_only=request.args.get("match") == "exact")
        return jsonify(result.model_dump())

    @app.route("/api/v1/meals", methods=["POST"])
    def meals_create():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "bad_request", "message": "JSON body required"}), 400
        req = SaveMealRequest(**payload)
        record = store.save_meal(req)
        return jsonify(record.model_dump()), 201

    @app.route("/api/v1/meals/from-estimate", methods=["POST"])
    def meals_from_estimate():
        """Save an LLM estimate returned by /api/v1/analyze/* as a meal record."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise BadRequest("JSON body required")
        try:
            estimate = clean_estimate(payload.get("estimate"))
        except ValueError:
            raise BadRequest("The estimate is not valid.") from None
        record = store.save_estimate(
            estimate,
            meal_type=payload.get("meal_type", "lunch"),
            user_id=payload.get("user_id", "default_user"),
        )
        return jsonify(record.model_dump()), 201

    @app.route("/api/v1/meals", methods=["GET"])
    def meals_list():
        user_id = request.args.get("user_id", "default_user")
        start_date = request.args.get("start_date")
        end_date = request.args.get("end_date")
        meal_type = request.args.get("meal_type")
        days_raw = request.args.get("days")
        limit_raw = request.args.get("limit", "100")

        days = int(days_raw) if days_raw is not None else (7 if not start_date and not end_date else None)
        limit = max(1, min(int(limit_raw), 500))
        records = store.list_meals(
            user_id=user_id,
            start_date=start_date,
            end_date=end_date,
            days=days,
            meal_type=meal_type,
            limit=limit,
        )
        return jsonify({"count": len(records), "meals": [r.model_dump() for r in records]})

    @app.route("/api/v1/meals/weekly-summary", methods=["GET"])
    def meals_weekly_summary():
        user_id = request.args.get("user_id", "default_user")
        end_date = request.args.get("end_date")
        days = int(request.args.get("days", "7"))
        summary = store.get_weekly_summary(user_id=user_id, end_date=end_date, days=days)
        return jsonify(summary.model_dump())

    @app.route("/api/v1/meals/rag-context", methods=["GET"])
    def meals_rag_context():
        user_id = request.args.get("user_id", "default_user")
        end_date = request.args.get("end_date")
        days = int(request.args.get("days", "7"))
        food_log = store.format_food_log_for_rag(user_id=user_id, days=days, end_date=end_date)
        summary = store.get_weekly_summary(user_id=user_id, end_date=end_date, days=days)
        return jsonify(
            {
                "user_id": user_id,
                "days": days,
                "food_log": food_log,
                "summary": summary.model_dump(),
            }
        )

    @app.route("/api/v1/meals/<meal_id>", methods=["GET"])
    def meals_get(meal_id: str):
        record = store.get_meal(meal_id)
        if record is None:
            return jsonify({"error": "not_found", "message": f"Meal record not found: {meal_id}"}), 404
        return jsonify(record.model_dump())

    @app.route("/api/v1/meals/<meal_id>", methods=["PUT"])
    def meals_update(meal_id: str):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "bad_request", "message": "JSON body required"}), 400
        req = UpdateMealRequest(**payload)
        record = store.update_meal(meal_id, req)
        if record is None:
            return jsonify({"error": "not_found", "message": f"Meal record not found: {meal_id}"}), 404
        return jsonify(record.model_dump())

    @app.route("/api/v1/meals/<meal_id>", methods=["DELETE"])
    def meals_delete(meal_id: str):
        deleted = store.delete_meal(meal_id)
        if not deleted:
            return jsonify({"error": "not_found", "message": f"Meal record not found: {meal_id}"}), 404
        return jsonify({"deleted": True, "id": meal_id})

    return app


def main() -> None:
    host = os.environ.get("NUTRILENS_HOST", "127.0.0.1")
    port = int(os.environ.get("NUTRILENS_PORT", "5001"))
    app = create_app()
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
