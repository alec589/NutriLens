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

function showFieldError(field, statusId, message) {
    status(statusId, message, true);
    field.focus();
}

const workspaceButtons = document.querySelectorAll(".workspace-modes button");
workspaceButtons.forEach((button) => {
    button.addEventListener("click", () => {
        workspaceButtons.forEach((option) => {
            const selected = option === button;
            option.setAttribute("aria-pressed", String(selected));
            byId(option.getAttribute("aria-controls")).hidden = !selected;
        });
    });
});

const textMealForm = byId("text-meal-form");
const textMealButton = textMealForm.querySelector("button");
textMealForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (textMealButton.disabled) return;
    const food = byId("typed-food");
    const portion = byId("typed-grams");
    const foodName = food.value.trim();
    if (!foodName) {
        showFieldError(food, "text-meal-status", "Enter the name of the food you ate.");
        return;
    }
    if (!portion.validity.valid || !Number.isFinite(portion.valueAsNumber)) {
        showFieldError(portion, "text-meal-status", "Enter a portion of at least 1 gram.");
        return;
    }
    textMealButton.disabled = true;
    status("text-meal-status", "Calculating nutrition…");
    try {
        const response = await post("/api/v1/nutrition/calculate", {
            items: [{food_name: foodName, grams: portion.valueAsNumber}],
        });
        const {items} = await response.json();
        const item = items[0];
        if (!item) {
            status("text-meal-status", "This food is missing from the nutrition catalog. You can describe your meal to the AI coach.", true);
            return;
        }
        const match = ["substring", "fuzzy"].includes(item.matched_by) ? "Closest catalog match" : "Catalog match";
        status("text-meal-status", `${match}: ${item.name_en} (${item.grams} g). ${item.calories_kcal.toFixed(1)} kcal · ${item.protein_g.toFixed(1)} g protein · ${item.carbs_g.toFixed(1)} g carbs · ${item.fat_g.toFixed(1)} g fat`);
    } catch (error) {
        status("text-meal-status", error.message, true);
    } finally {
        textMealButton.disabled = false;
    }
});

const coachForm = byId("coach-form");
const coachButton = coachForm.querySelector("button");
const coachQuestion = byId("coach-question");
const coachMessages = [];

function appendCoachMessage(label, content) {
    const message = document.createElement("p");
    const speaker = document.createElement("strong");
    speaker.textContent = `${label}: `;
    message.append(speaker, content);
    byId("coach-messages").append(message);
}

coachForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const content = coachQuestion.value.trim();
    if (coachButton.disabled) return;
    if (!content) {
        showFieldError(coachQuestion, "coach-status", "Enter a question for the AI coach.");
        return;
    }
    coachButton.disabled = true;
    coachQuestion.readOnly = true;
    status("coach-status", "Waiting for the coach…");
    try {
        const question = {content};
        const response = await post("/api/v1/coach", {messages: [...coachMessages.slice(-10), question]});
        const {answer} = await response.json();
        coachMessages.push(question, {content: answer.slice(0, 4000)});
        appendCoachMessage("You", content);
        appendCoachMessage("NutriLens", answer);
        coachQuestion.value = "";
        status("coach-status");
    } catch (error) {
        status("coach-status", error.message, true);
    } finally {
        coachQuestion.readOnly = false;
        coachButton.disabled = false;
    }
});

const photoForm = byId("photo-form");
const photoInput = byId("meal-photo");
const analyzeButton = byId("analyze-ingredients");
const identifyButton = byId("identify-dish");
const ingredientForm = byId("ingredient-form");
const ingredientRows = byId("ingredient-rows");
const ingredientBreakdown = byId("ingredient-breakdown");
const dish = byId("dish");
const grams = byId("grams");
let selectedPhoto;
let photoUrl;
let photoVersion = 0;
let nutritionVersion = 0;

function setPhotoButtonsDisabled(disabled) {
    analyzeButton.disabled = disabled;
    identifyButton.disabled = disabled;
}

function selectPhoto(file) {
    photoVersion++;
    nutritionVersion++;
    selectedPhoto = undefined;
    setPhotoButtonsDisabled(true);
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
    setPhotoButtonsDisabled(false);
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

function addIngredient(name = "", grams = "") {
    const row = document.createElement("div");
    row.className = "ingredient-row";
    const food = document.createElement("input");
    food.type = "text";
    food.maxLength = 100;
    food.placeholder = "Food name";
    food.setAttribute("aria-label", "Food name");
    food.value = name;
    const portion = document.createElement("input");
    portion.type = "number";
    portion.min = "0";
    portion.step = "any";
    portion.placeholder = "Grams";
    portion.value = grams;
    portion.setAttribute("aria-label", "Portion in grams");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => {
        row.remove();
        clearIngredientEstimate();
    });
    row.append(food, portion, remove);
    ingredientRows.append(row);
    return food;
}

function clearIngredientEstimate() {
    nutritionVersion++;
    ingredientBreakdown.hidden = true;
    status("ingredient-status");
}

byId("add-ingredient").addEventListener("click", () => {
    clearIngredientEstimate();
    addIngredient().focus();
});
ingredientRows.addEventListener("input", clearIngredientEstimate);

function nutritionText(value) {
    return `${value.calories_kcal.toFixed(1)} kcal · ${value.carbs_g.toFixed(1)} g carbs · ${value.protein_g.toFixed(1)} g protein · ${value.fat_g.toFixed(1)} g fat`;
}

ingredientForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearIngredientEstimate();
    const version = nutritionVersion;
    const items = [];
    for (const row of ingredientRows.children) {
        const [food, portion] = row.querySelectorAll("input");
        if (!food.value.trim() || !(portion.valueAsNumber > 0)) {
            showFieldError(!food.value.trim() ? food : portion, "ingredient-status", "Enter a food name and a positive weight for each row.");
            return;
        }
        items.push({food_name: food.value.trim(), grams: portion.valueAsNumber});
    }
    if (!items.length) {
        status("ingredient-status", "Add at least one food.", true);
        return;
    }
    status("ingredient-status", "Calculating nutrition…");
    try {
        const response = await post("/api/v1/nutrition/calculate", {items});
        const result = await response.json();
        if (version !== nutritionVersion) return;
        const lines = result.items.map((item) => {
            const line = document.createElement("li");
            line.textContent = `${item.name_en} · ${item.grams} g · ${item.calories_kcal.toFixed(1)} kcal`;
            return line;
        });
        ingredientBreakdown.replaceChildren(...lines);
        ingredientBreakdown.hidden = !lines.length;
        const missing = result.unmatched_items;
        if (missing.length) {
            const partial = lines.length ? `Partial total: ${nutritionText(result.totals)}. ` : "";
            status("ingredient-status", `${partial}No nutrition data for: ${missing.join(", ")}.`, true);
            return;
        }
        status("ingredient-status", `Estimated total: ${nutritionText(result.totals)}`);
    } catch (error) {
        if (version === nutritionVersion) status("ingredient-status", error.message, true);
    }
});

async function analyzeIngredients(body, version) {
    let ingredients = [];
    let dishName = "";
    let message = "";
    try {
        const response = await request("/api/v1/meal-ingredients", {method: "POST", body});
        ({dish_name: dishName, ingredients} = await response.json());
        if (!ingredients.length) message = "No foods were suggested. Enter what you ate below.";
    } catch (error) {
        message = error.message;
    }
    if (version !== photoVersion) return;
    ingredientRows.replaceChildren();
    clearIngredientEstimate();
    byId("ingredient-dish-name").textContent = dishName || "Meal ingredients";
    if (ingredients.length) {
        ingredients.forEach(({name, grams}) => addIngredient(name, grams));
    } else {
        addIngredient();
    }
    ingredientForm.hidden = false;
    byId("photo-result").hidden = false;
    status("photo-status", message);
    if (ingredients.length) ingredientForm.requestSubmit();
}

byId("switch-to-ingredients").addEventListener("click", () => photoForm.requestSubmit(analyzeButton));

photoForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedPhoto) return;
    const version = ++photoVersion;
    nutritionVersion++;
    setPhotoButtonsDisabled(true);
    byId("photo-result").hidden = true;
    byId("single-dish-panel").hidden = true;
    ingredientForm.hidden = true;
    byId("nutrition-result").hidden = true;
    status("nutrition-status");
    status("photo-status", "Identifying your meal…");
    const body = new FormData();
    body.append("image", selectedPhoto);
    try {
        if (event.submitter !== identifyButton) {
            await analyzeIngredients(body, version);
            return;
        }
        const [recognition, catalog] = await Promise.all([
            request("/api/v1/recognize?top_k=3&model=cwfood309", {method: "POST", body})
                .then((response) => response.json())
                .catch(() => null),
            request("/api/v1/nutrition/catalog").then((response) => response.json()),
        ]);
        if (version !== photoVersion) return;
        const candidates = recognition?.candidates ?? [];
        const catalogKeys = new Set(catalog.map((entry) => entry.key));
        const rankedDishes = candidates.map((candidate) => {
            const row = document.createElement("li");
            const hasNutrition = candidate.nutrition_per_100g && catalogKeys.has(candidate.dish_key);
            row.textContent = hasNutrition ? candidate.name_en : `${candidate.name_en} · No nutrition entry`;
            return row;
        });
        byId("ranked-dishes").replaceChildren(...rankedDishes);
        byId("recognition-model").textContent = recognition?.model_name ?? "";
        const suggestions = candidates.filter((candidate) =>
            candidate.nutrition_per_100g && catalogKeys.has(candidate.dish_key)
        ).map((candidate) => ({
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
        byId("single-dish-panel").hidden = false;
        byId("photo-result").hidden = false;
        grams.disabled = true;
        const message = !candidates.length ? "No suggestions available. Choose a dish manually or analyze by ingredients."
            : !suggestions.length ? "The suggested dishes are missing from the nutrition catalog. Try ingredient analysis."
            : "";
        status("photo-status", message);
    } catch (error) {
        if (version === photoVersion) status("photo-status", error.message, true);
    } finally {
        if (version === photoVersion) setPhotoButtonsDisabled(false);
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
    const question = byId("question");
    if (!question.value.trim()) {
        showFieldError(question, "recommendation-status", "Enter what you would like to eat.");
        return;
    }
    recommendationButton.disabled = true;
    status("recommendation-status", "Building your recommendation…");
    try {
        const response = await post("/api/v1/recommendations", {
            question: question.value.trim(),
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
