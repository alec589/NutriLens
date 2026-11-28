const byId = (id) => document.getElementById(id);

async function request(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.message || "The request failed. Please try again.");
    }
    return response;
}

async function post(url, data) {
    return request(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(data),
    });
}

function status(id, message = "", error = false) {
    const element = byId(id);
    element.textContent = message;
    element.dataset.error = String(error);
}

const photoForm = byId("photo-form");
const photoInput = byId("meal-photo");
const identifyButton = photoForm.querySelector("button");
const dish = byId("dish");
const grams = byId("grams");
let selectedPhoto;
let photoUrl;
let photoVersion = 0;
let nutritionVersion = 0;

function selectPhoto(file) {
    photoVersion++;
    nutritionVersion++;
    selectedPhoto = undefined;
    identifyButton.disabled = true;
    byId("photo-result").hidden = true;
    byId("nutrition-result").hidden = true;
    status("photo-status");
    status("nutrition-status");
    if (photoUrl) {
        URL.revokeObjectURL(photoUrl);
        photoUrl = undefined;
    }
    if (!file) return;
    if (!/\.(jpe?g|png|webp)$/i.test(file.name)) {
        status("photo-status", "Choose a JPG, PNG, or WebP image.", true);
        return;
    }
    if (file.size > 10 * 1024 * 1024 || file.size === 0) {
        status("photo-status", "Choose a photo between 1 byte and 10 MB.", true);
        return;
    }
    selectedPhoto = file;
    identifyButton.disabled = false;
    photoUrl = URL.createObjectURL(file);
    byId("photo-preview").src = photoUrl;
    status("photo-status", `Selected: ${file.name}`);
}

photoInput.addEventListener("change", () => selectPhoto(photoInput.files[0]));
photoForm.addEventListener("dragover", (event) => {
    event.preventDefault();
    photoForm.classList.add("dragging");
});
photoForm.addEventListener("dragleave", () => photoForm.classList.remove("dragging"));
photoForm.addEventListener("drop", (event) => {
    event.preventDefault();
    photoForm.classList.remove("dragging");
    const file = event.dataTransfer.files[0];
    if (!file) return;
    const selection = new DataTransfer();
    selection.items.add(file);
    photoInput.files = selection.files;
    selectPhoto(file);
});

photoForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedPhoto) return;
    const version = ++photoVersion;
    nutritionVersion++;
    identifyButton.disabled = true;
    byId("photo-result").hidden = true;
    byId("nutrition-result").hidden = true;
    status("nutrition-status");
    status("photo-status", "Identifying your meal…");
    const body = new FormData();
    body.append("image", selectedPhoto);
    try {
        const [recognition, catalog] = await Promise.all([
            request("/api/v1/recognize?top_k=3", {method: "POST", body})
                .then((response) => response.json())
                .catch(() => null),
            request("/api/v1/nutrition/catalog").then((response) => response.json()),
        ]);
        if (version !== photoVersion) return;
        const suggestions = (recognition?.candidates ?? []).map((candidate) => ({
            key: candidate.dish_key,
            name_en: `${candidate.name_en} (suggested match)`,
            default_serving_g: candidate.default_portion_g,
        }));
        const suggestedKeys = new Set(suggestions.map((entry) => entry.key));
        const choices = [...suggestions, ...catalog.filter((entry) => !suggestedKeys.has(entry.key))];
        const placeholder = new Option("Select a dish", "");
        placeholder.disabled = true;
        dish.replaceChildren(placeholder);
        for (const entry of choices) {
            const option = new Option(entry.name_en, entry.key);
            option.dataset.grams = entry.default_serving_g;
            dish.add(option);
        }
        dish.value = "";
        byId("photo-result").hidden = false;
        grams.disabled = true;
        status("photo-status", suggestions.length ? "" : "No suggestions available. Choose a dish manually.");
    } catch (error) {
        if (version === photoVersion) status("photo-status", error.message, true);
    } finally {
        if (version === photoVersion) identifyButton.disabled = false;
    }
});

async function updateNutrition() {
    const version = ++nutritionVersion;
    byId("nutrition-result").hidden = true;
    status("nutrition-status");
    if (!dish.value || !Number.isFinite(grams.valueAsNumber) || !grams.checkValidity()) return;
    status("nutrition-status", "Calculating nutrition…");
    try {
        const response = await post("/api/v1/nutrition/calculate", {
            items: [{food_name: dish.value, grams: grams.valueAsNumber}],
        });
        const result = await response.json();
        if (version !== nutritionVersion) return;
        if (!result.items.length) {
            status("nutrition-status", "Nutrition data is unavailable for this dish.");
            return;
        }
        const totals = result.totals;
        byId("calories").textContent = `${totals.calories_kcal.toFixed(1)} kcal`;
        byId("protein").textContent = `${totals.protein_g.toFixed(1)} g`;
        byId("carbs").textContent = `${totals.carbs_g.toFixed(1)} g`;
        byId("fat").textContent = `${totals.fat_g.toFixed(1)} g`;
        byId("nutrition-result").hidden = false;
        status("nutrition-status");
    } catch (error) {
        if (version === nutritionVersion) status("nutrition-status", error.message, true);
    }
}

dish.addEventListener("change", () => {
    grams.disabled = false;
    grams.value = dish.selectedOptions[0].dataset.grams;
    updateNutrition();
});
grams.addEventListener("change", updateNutrition);

const imageButton = byId("generate-image");
const generatedImage = byId("generated-image");
const recommendationForm = byId("recommendation-form");
const recommendationButton = recommendationForm.querySelector("button");
let imageVersion = 0;
let generatedUrl;
let recommendation;

function showRecommendation(value, source) {
    recommendation = value;
    byId("recommendation-source").textContent = source;
    byId("meal-name").textContent = value.meal_name;
    byId("nutrition-advice").textContent = value.nutrition_advice;
    byId("ingredients").replaceChildren(...value.ingredients.map((ingredient) => {
        const item = document.createElement("li");
        item.textContent = ingredient;
        return item;
    }));
    imageVersion++;
    generatedImage.hidden = true;
    generatedImage.removeAttribute("src");
    if (generatedUrl) {
        URL.revokeObjectURL(generatedUrl);
        generatedUrl = undefined;
    }
    imageButton.disabled = !value.image_prompt.trim();
    status("image-status");
}

recommendationForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (recommendationButton.disabled) return;
    recommendationButton.disabled = true;
    status("recommendation-status", "Building your recommendation…");
    try {
        const response = await post("/api/v1/recommendations", {
            question: byId("question").value,
            food_log: byId("food-log").value,
        });
        showRecommendation(await response.json(), "AI-generated recommendation");
        status("recommendation-status");
    } catch (error) {
        status("recommendation-status", error.message, true);
    } finally {
        recommendationButton.disabled = false;
    }
});

imageButton.addEventListener("click", async () => {
    const version = ++imageVersion;
    imageButton.disabled = true;
    status("image-status", "Generating your meal image. This can take a few minutes…");
    try {
        const response = await post("/api/v1/meal-image", {image_prompt: recommendation.image_prompt});
        const image = await response.blob();
        if (version !== imageVersion) return;
        if (generatedUrl) URL.revokeObjectURL(generatedUrl);
        generatedUrl = URL.createObjectURL(image);
        generatedImage.src = generatedUrl;
        generatedImage.hidden = false;
        status("image-status");
    } catch (error) {
        if (version === imageVersion) status("image-status", error.message, true);
    } finally {
        if (version === imageVersion) imageButton.disabled = false;
    }
});

showRecommendation({
    meal_name: "Tofu rice bowl",
    ingredients: ["tofu", "rice", "broccoli"],
    nutrition_advice: "Serve the tofu and rice with broccoli for extra fiber.",
    image_prompt: "An overhead photo of a tofu rice bowl with broccoli.",
}, "Sample recommendation");
