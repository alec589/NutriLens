"""Flask REST API for NutriLens Member A (Food Recognition, Nutrition Lookup & Meal Logging)."""

import base64
import io
import json
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image
from pydantic import ValidationError

from backend.food_recognition.service import FoodRecognitionService, get_recognition_service
from backend.food_recognition.preprocessing import load_pil_image
from backend.meal_logging.meal_store import MealStore, get_meal_store
from backend.meal_logging.nutrition_db import NutritionDB, get_nutrition_db
from backend.meal_logging.schemas import ConfirmedFoodItemInput, SaveMealRequest, UpdateMealRequest
from backend.nutrition_intelligence.llm import MissingOpenAIKey, generate_response

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_app(
    recognition_service: Optional[FoodRecognitionService] = None,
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
    recognizer = recognition_service or get_recognition_service()
    wide_recognizer = None
    wide_model_lock = Lock()
    image_model = None
    image_lock = Lock()

    @app.after_request
    def _add_cors_headers(response):
        if request.path not in {"/api/v1/recommendations", "/api/v1/meal-image", "/api/v1/coach", "/api/v1/meal-ingredients"}:
            response.headers["Access-Control-Allow-Origin"] = "*"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return response

    @app.errorhandler(ValidationError)
    def _handle_validation_error(err: ValidationError):
        return jsonify({"error": "validation_error", "details": err.errors()}), 400

    @app.errorhandler(ValueError)
    def _handle_value_error(err: ValueError):
        return jsonify({"error": "bad_request", "message": str(err)}), 400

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
            raise ValueError("A JSON object is required.")
        question = payload.get("question")
        food_log = payload.get("food_log", "")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1500:
            raise ValueError("Enter a question between 1 and 1500 characters.")
        if not isinstance(food_log, str) or len(food_log) > 6000:
            raise ValueError("Keep the food log under 6000 characters.")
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
            raise ValueError("Send a question with up to five previous turns.")

        conversation = [{
            "role": "developer",
            "content": (
                "You are NutriLens's nutrition coach. Respond in the user's language. "
                "Answer questions about meals and dietary habits using the conversation. "
                "Ask for missing ingredients or portions when needed. "
                "Do not invent measured quantities or present guesses as database results."
            ),
        }]
        for index, message in enumerate(messages):
            role = "user" if index % 2 == 0 else "assistant"
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not 1 <= len(content.strip()) <= 4000:
                raise ValueError("Keep each conversation message between 1 and 4000 characters.")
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

    @app.post("/api/v1/meal-ingredients")
    def meal_ingredients():
        upload = request.files.get("image")
        if upload is None:
            raise ValueError("Upload a meal photo.")
        limit = 10 * 1024 * 1024
        raw = upload.stream.read(limit + 1)
        if len(raw) > limit:
            return jsonify(message="Choose a photo under 10 MB."), 413
        try:
            photo = load_pil_image(raw)
            photo.thumbnail((1280, 1280))
        except (OSError, Image.DecompressionBombError):
            raise ValueError("Choose a readable meal photo.") from None

        output = io.BytesIO()
        photo.save(output, format="JPEG", quality=85)
        image_url = "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")
        try:
            answer = generate_response([{"role": "user", "content": [
                {"type": "input_text", "text": (
                    "Identify up to five distinct dishes actually visible in this meal photo, not alternative guesses. "
                    "Use one descriptive dish name for a mixed dish, such as a chicken and avocado salad. "
                    "List up to 10 distinct foods or visible ingredients across the meal. "
                    "Use short English names. Do not list a combined dish and its components "
                    "together. Omit uncertain hidden ingredients. Estimate a rough weight in grams "
                    "for each visible item based on a typical portion and relative size. "
                    'Return only JSON: {"dish_names":["dish name"],"ingredients":[{"name":"food name","grams":30}]}. '
                    "Return empty lists if no food is visible."
                )},
                {"type": "input_image", "image_url": image_url},
            ]}])
            answer = answer.strip()
            if answer.startswith("```") and answer.endswith("```"):
                answer = answer.partition("\n")[2][:-3]
            result = json.loads(answer)
            ingredients = result.get("ingredients") if isinstance(result, dict) else None
            if not isinstance(ingredients, list):
                raise ValueError("Invalid ingredient response")
            raw_names = result.get("dish_names")
            if not isinstance(raw_names, list):
                raise ValueError("Invalid dish names")
            dish_names = {}
            for name in raw_names[:5]:
                if isinstance(name, str) and name.strip():
                    name = name.strip()[:98]
                    dish_names.setdefault(name.casefold(), name)
            items = {}
            for item in ingredients[:10]:
                if not isinstance(item, dict):
                    continue
                name, grams = item.get("name"), item.get("grams")
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
                    continue
                if type(grams) not in (float, int) or not 0 < grams <= 5000 or not math.isfinite(grams):
                    continue
                name = name.strip()
                items.setdefault(name.casefold(), {"name": name, "grams": grams})
            return jsonify(
                dish_name=" + ".join(dish_names.values()),
                dish_names=list(dish_names.values()),
                ingredients=list(items.values()),
            )
        except MissingOpenAIKey as error:
            return jsonify(message=str(error)), 503
        except ImportError:
            return jsonify(message="Install the OpenAI package in the Flask Python environment."), 503
        except Exception:
            app.logger.exception("Meal ingredient analysis failed")
            return jsonify(message="Could not suggest ingredients. You can enter them manually."), 502

    @app.post("/api/v1/meal-image")
    def meal_image():
        nonlocal image_model
        payload = request.get_json(silent=True)
        prompt = payload.get("image_prompt") if isinstance(payload, dict) else None
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 3000:
            raise ValueError("Provide an image description between 1 and 3000 characters.")

        try:
            from backend.meal_generation.diffusion import generate_meal_image, load_image_model

            with image_lock:
                if image_model is None:
                    image_model = load_image_model()
                image = generate_meal_image(prompt.strip(), image_model)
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
                "cnn_model": recognizer.model_name,
                "cnn_backend": recognizer.backend_name,
                "num_classes": recognizer.num_classes,
                "nutrition_entries": len(db.list_all()),
                "db_path": str(store.db_path),
            }
        )

    @app.route("/api/v1/recognize", methods=["POST"])
    def recognize():
        nonlocal wide_recognizer
        top_k_raw = request.args.get("top_k") or request.form.get("top_k")
        image_input: Any = None

        if "image" in request.files or "file" in request.files:
            file_storage = request.files.get("image") or request.files.get("file")
            if file_storage is None or not file_storage.filename and file_storage.content_length == 0:
                return jsonify({"error": "bad_request", "message": "Empty image upload"}), 400
            image_input = io.BytesIO(file_storage.read())
        else:
            payload = request.get_json(silent=True) or {}
            if top_k_raw is None and "top_k" in payload:
                top_k_raw = payload["top_k"]
            if "image_base64" in payload and payload["image_base64"]:
                b64_str = str(payload["image_base64"])
                if "," in b64_str and b64_str.startswith("data:"):
                    b64_str = b64_str.split(",", 1)[1]
                image_input = base64.b64decode(b64_str)
            elif "image_path" in payload and payload["image_path"]:
                image_input = str(payload["image_path"])

        if image_input is None:
            return (
                jsonify(
                    {
                        "error": "bad_request",
                        "message": "Provide multipart 'image'/'file', or JSON 'image_base64' / 'image_path'.",
                    }
                ),
                400,
            )

        try:
            top_k = int(top_k_raw) if top_k_raw is not None else 5
        except (TypeError, ValueError):
            return jsonify({"error": "bad_request", "message": "top_k must be an integer"}), 400

        try:
            active_recognizer = recognizer
            if request.args.get("model") == "cwfood309" and recognition_service is None:
                with wide_model_lock:
                    if wide_recognizer is None:
                        try:
                            from backend.food_recognition.cwfood309 import CWFoodRecognizer

                            wide_recognizer = CWFoodRecognizer(db)
                        except (ImportError, FileNotFoundError):
                            app.logger.info("CWFood 309 assets or dependencies unavailable; using the local model.")
                    if wide_recognizer is not None:
                        active_recognizer = wide_recognizer
            result = active_recognizer.recognize(image_input, top_k=top_k)
        except FileNotFoundError as exc:
            return jsonify({"error": "not_found", "message": str(exc)}), 404
        except Exception as exc:
            return jsonify({"error": "recognition_failed", "message": str(exc)}), 400

        return jsonify(result.model_dump())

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
