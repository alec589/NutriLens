import base64
import hashlib
import io
import json
import logging
from pathlib import Path

import streamlit as st
from PIL import Image

from backend.meal_logging.nutrition_db import get_nutrition_db

from backend.nutrition_intelligence.validator import validate_response


st.set_page_config(page_title="NutriLens", page_icon="🍽️", layout="wide")

st.html("""
<style>
    :root {
        --nl-paper: #faf6ee;
        --nl-ink: #241d17;
        --nl-muted: #6c5c50;
        --nl-accent: #a43c10;
        --nl-line: #e9dbce;
    }
    .stApp, [data-testid="stHeader"] { background: var(--nl-paper); color: var(--nl-ink); }
    .stApp { color-scheme: light; }
    .stApp [data-testid="stMainBlockContainer"] {
        max-width: 76rem;
        padding: 2.25rem clamp(1rem, 4vw, 3rem) 4rem;
    }
    .nl-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
        border-bottom: 1px solid var(--nl-line);
        padding: .75rem 0 1.1rem;
    }
    .nl-brand { display: inline-flex; align-items: center; gap: .65rem; font-size: 1.45rem; font-weight: 800; }
    .nl-brand-mark {
        display: inline-grid;
        place-items: center;
        width: 2rem;
        height: 2rem;
        border-radius: .65rem;
        background: var(--nl-accent);
        color: white;
    }
    .nl-links { display: flex; flex-wrap: wrap; gap: 1.25rem; }
    .nl-links a { color: var(--nl-ink); text-decoration: none; font-weight: 650; }
    .nl-links a:hover { text-decoration: underline; }
    .nl-hero {
        display: grid;
        grid-template-columns: 1.12fr 1fr;
        align-items: center;
        gap: clamp(1.75rem, 5vw, 4.5rem);
        padding: clamp(1.75rem, 5vw, 4rem) 0;
    }
    .nl-kicker { color: var(--nl-accent); font-size: .9rem; font-weight: 750; letter-spacing: .12em; }
    .nl-hero h1 {
        color: var(--nl-ink);
        font-size: clamp(2.5rem, 5.3vw, 5rem);
        line-height: 1.12;
        letter-spacing: -.055em;
        padding: 0;
        margin: .75rem 0 1.25rem;
    }
    .nl-hero h1 span { display: block; color: var(--nl-accent); }
    .nl-hero p, .nl-section p { color: var(--nl-muted); font-size: 1.05rem; line-height: 1.75; }
    .nl-cta {
        display: inline-flex;
        align-items: center;
        min-height: 2.9rem;
        margin-top: .75rem;
        padding: 0 1.25rem;
        border-radius: .75rem;
        background: var(--nl-accent);
        color: white !important;
        text-decoration: none !important;
        font-weight: 750;
    }
    .nl-cta:hover { background: #82300d; }
    .nl-example {
        margin: 0;
        overflow: hidden;
        border: 1px solid var(--nl-line);
        border-radius: 1.5rem;
        background: #fffdf9;
        box-shadow: 0 1rem 2.75rem #6e3a1b1a;
    }
    .nl-example img { display: block; width: 100%; aspect-ratio: 6 / 5; object-fit: cover; }
    .nl-example figcaption {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: .75rem;
        flex-wrap: wrap;
        padding: 1rem 1.25rem;
    }
    .nl-example figcaption span { color: var(--nl-muted); font-size: .875rem; }
    .nl-section { border-top: 1px solid var(--nl-line); padding-top: 2rem; scroll-margin-top: 4rem; }
    .nl-section h2 { color: var(--nl-ink); font-size: clamp(1.8rem, 4vw, 2.65rem); padding: 0; }
    .st-key-meal-photo [data-testid="stFileUploaderDropzone"] {
        background: #fffdf9;
        border: 1px dashed #bb623d;
        border-radius: 1rem;
        padding: clamp(1rem, 4vw, 2.25rem);
    }
    .stApp [data-testid="stBaseButton-primary"] {
        background: var(--nl-accent);
        border-color: var(--nl-accent);
        color: white;
    }
    .stApp [data-testid="stBaseButton-primary"]:hover { background: #82300d; border-color: #82300d; color: white; }
    .nutrilens-preview {
        display: grid;
        min-height: 11rem;
        place-items: center;
        padding: 1rem;
        border: 1px dashed var(--nl-line);
        border-radius: .85rem;
        color: var(--nl-muted);
        background: #fffdf9;
        text-align: center;
    }
    @media (max-width: 680px) {
        .nl-hero { grid-template-columns: 1fr; }
        .nl-example img { aspect-ratio: 4 / 3; }
    }
</style>
""")


@st.cache_data
def meal_photo_url():
    photo = Path(__file__).resolve().parent / "assets" / "tofu-rice-bowl.webp"
    return "data:image/webp;base64," + base64.b64encode(photo.read_bytes()).decode("ascii")


st.html(f"""
    <nav class="nl-nav" aria-label="Main navigation">
        <span class="nl-brand"><span class="nl-brand-mark" aria-hidden="true">◉</span>NutriLens</span>
        <div class="nl-links">
            <a href="#meal-analysis">Photo Analysis</a>
            <a href="#meal-recommendation">Meal Recommendations</a>
        </div>
    </nav>
    <section class="nl-hero">
        <div>
            <div class="nl-kicker">AI Food Recognition &amp; Nutrition</div>
            <h1>Snap your meal.<span>See what’s on your plate.</span></h1>
            <p>Upload a meal photo, confirm the dish, and see estimated calories, protein, carbs, and fat for your portion.</p>
            <a class="nl-cta" href="#meal-analysis">Upload a photo</a>
        </div>
        <figure class="nl-example">
            <img src="{meal_photo_url()}" alt="A rice bowl with golden tofu and broccoli">
            <figcaption><strong>Tofu rice bowl</strong><span>Sample meal photo</span></figcaption>
        </figure>
    </section>
    <section class="nl-section" id="meal-analysis">
        <h2>Analyze Your Meal</h2>
        <p>Choose or drag in a clear photo of your meal. NutriLens will suggest dishes for you to confirm.</p>
    </section>
""")

def show_nutrition(candidates, photo_id):
    entries = {entry.key: entry for entry in get_nutrition_db().list_all()}
    suggestions = {candidate.dish_key: candidate for candidate in candidates}
    options = [*suggestions, *(key for key in entries if key not in suggestions)]

    def dish_label(key):
        if key in suggestions:
            return f"{suggestions[key].name_en} (suggested match)"
        return entries[key].name_en

    dish_key = st.selectbox(
        "Confirm a dish or search for another",
        options,
        index=None,
        placeholder="Select a dish",
        format_func=dish_label,
        key=f"meal-candidate-{photo_id}",
    )
    if dish_key is None:
        return

    candidate = suggestions.get(dish_key)
    entry = entries.get(dish_key)
    nutrition = candidate.nutrition_per_100g if candidate else entry.per_100g
    if nutrition is None:
        st.info("Nutrition data is unavailable for this dish.")
        return

    portion = candidate.default_portion_g if candidate else entry.default_serving_g
    grams = st.number_input(
        "Portion (grams)",
        min_value=1.0,
        value=float(portion),
        step=10.0,
        key=f"meal-portion-{photo_id}-{dish_key}",
    )
    for metrics in (
        (("Calories", nutrition.calories_kcal, "kcal"), ("Protein", nutrition.protein_g, "g")),
        (("Carbs", nutrition.carbs_g, "g"), ("Fat", nutrition.fat_g, "g")),
    ):
        for column, (label, value, unit) in zip(st.columns(2), metrics):
            column.metric(label, f"{value * grams / 100:.1f} {unit}")
    st.caption("Nutrition values are estimates based on the selected dish and portion.")


def show_photo_analysis(photo_bytes, photo_id):
    try:
        with Image.open(io.BytesIO(photo_bytes)) as image:
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        st.error("We couldn’t open this photo. Please upload another image.")
        return

    photo_column, result_column = st.columns([1, 1.5], gap="large")
    with photo_column:
        st.image(photo_bytes, width="stretch")
    with result_column:
        if st.button("Identify food", type="primary"):
            try:
                from backend.food_recognition.service import get_recognition_service

                with st.spinner("Identifying your meal…"):
                    result = get_recognition_service().recognize(photo_bytes, top_k=3)
                st.session_state["meal_analysis"] = (photo_id, result.candidates)
            except Exception:
                logging.getLogger(__name__).exception("Meal photo recognition failed")
                st.error("We couldn’t identify a dish in this photo. You can still select a dish manually.")
                st.session_state["meal_analysis"] = (photo_id, [])

        if "meal_analysis" in st.session_state:
            show_nutrition(st.session_state["meal_analysis"][1], photo_id)


photo = st.file_uploader("Choose a meal photo", type=["jpg", "jpeg", "png", "webp"], key="meal-photo")
if photo is None:
    st.session_state.pop("meal_analysis", None)
else:
    photo_bytes = photo.getvalue()
    photo_id = hashlib.sha256(photo_bytes).hexdigest()
    if st.session_state.get("meal_analysis", (None, None))[0] != photo_id:
        st.session_state.pop("meal_analysis", None)
    show_photo_analysis(photo_bytes, photo_id)

st.html("""
    <section class="nl-section" id="meal-recommendation">
        <h2>Meal Recommendations</h2>
    </section>
""")

recommendation = {
    "meal_name": "Tofu rice bowl",
    "ingredients": ["tofu", "rice", "broccoli"],
    "nutrition_advice": "Serve the tofu and rice with broccoli for extra fiber.",
    "image_prompt": "An overhead photo of a tofu rice bowl with broccoli.",
}

with st.expander("Import a meal recommendation"):
    uploaded_file = st.file_uploader("Upload a recommendation JSON file", type="json")
    if uploaded_file is None:
        st.caption("Showing the sample recommendation.")
    else:
        try:
            data = json.load(uploaded_file)
            recommendation = validate_response(data)
        except ValueError as error:
            st.error(f"Could not read the recommendation file. {error}")
            st.caption("Showing the sample recommendation.")

details, preview = st.columns(2, gap="medium")

with details, st.container(border=True):
    st.header(recommendation["meal_name"])
    st.subheader("Ingredients")
    for ingredient in recommendation["ingredients"]:
        st.text(f"• {ingredient}")

    st.divider()
    st.subheader("Nutrition advice")
    st.write(recommendation["nutrition_advice"])

with preview, st.container(border=True):
    st.header("Meal image")
    image_prompt = recommendation["image_prompt"]
    if st.button("Generate meal image", type="primary"):
        from backend.meal_generation.diffusion import generate_meal_image, load_image_model

        with st.spinner("Generating your meal image…"):
            # Load the model once per browser session.
            if "image_model" not in st.session_state:
                st.session_state["image_model"] = load_image_model()
            image_model = st.session_state["image_model"]
            image = generate_meal_image(image_prompt, image_model)
        st.session_state["meal_image"] = (image_prompt, image)

    # Keep showing the saved image as long as the prompt stays the same.
    saved_image = st.session_state.get("meal_image")
    if saved_image is not None and saved_image[0] == image_prompt:
        st.image(saved_image[1])
    else:
        st.html('<div class="nutrilens-preview">Your generated meal image will appear here.</div>')
