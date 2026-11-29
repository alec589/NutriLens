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

const photoDropZone = byId("photo-drop-zone");
const photoInput = byId("meal-photo");
const ingredientForm = byId("ingredient-form");
const ingredientRows = byId("ingredient-rows");
let photoUrl;
let photoVersion = 0;
let nutritionVersion = 0;

function selectPhoto(file) {
    if (!file) return;
    const version = ++photoVersion;
    clearIngredientEstimate();
    ingredientForm.hidden = true;
    byId("photo-result").hidden = true;
    if (photoUrl) {
        URL.revokeObjectURL(photoUrl);
        photoUrl = undefined;
    }
    if (!/\.(jpe?g|png|webp)$/i.test(file.name)) {
        status("photo-status", "Choose a JPG, PNG, or WebP image.", true);
        return;
    }
    if (file.size > 10 * 1024 * 1024 || file.size === 0) {
        status("photo-status", "Choose a photo between 1 byte and 10 MB.", true);
        return;
    }
    photoUrl = URL.createObjectURL(file);
    byId("photo-preview").src = photoUrl;
    byId("photo-result").hidden = false;
    status("photo-status", "Analyzing your meal…");
    const body = new FormData();
    body.append("image", file);
    analyzeIngredients(body, version);
}

photoInput.addEventListener("change", () => {
    const file = photoInput.files[0];
    photoInput.value = "";
    selectPhoto(file);
});
photoDropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    photoDropZone.classList.add("dragging");
});
photoDropZone.addEventListener("dragleave", () => photoDropZone.classList.remove("dragging"));
photoDropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    photoDropZone.classList.remove("dragging");
    selectPhoto(event.dataTransfer.files[0]);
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
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Remove ingredient");
    remove.addEventListener("click", () => {
        row.remove();
        clearIngredientEstimate();
    });
    const estimate = document.createElement("span");
    estimate.className = "ingredient-estimate";
    estimate.hidden = true;
    row.append(food, portion, remove, estimate);
    ingredientRows.append(row);
    return food;
}

function clearIngredientEstimate() {
    nutritionVersion++;
    byId("meal-summary").hidden = true;
    ingredientRows.querySelectorAll(".ingredient-estimate").forEach((estimate) => {
        estimate.hidden = true;
    });
    status("ingredient-status");
}

byId("add-ingredient").addEventListener("click", () => {
    clearIngredientEstimate();
    addIngredient().focus();
});
ingredientRows.addEventListener("input", clearIngredientEstimate);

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
        const response = await post("/api/v1/nutrition/calculate?match=exact", {items});
        const result = await response.json();
        if (version !== nutritionVersion) return;
        const missing = new Set(result.unmatched_items);
        const matches = result.items.values();
        ingredientRows.querySelectorAll(".ingredient-estimate").forEach((estimate, index) => {
            const item = missing.has(items[index].food_name) ? null : matches.next().value;
            estimate.textContent = item ? `${item.calories_kcal.toFixed(1)} kcal` : "No nutrition data";
            estimate.dataset.missing = String(!item);
            estimate.hidden = false;
        });
        if (!result.items.length) {
            status("ingredient-status", "No nutrition data for these ingredients.", true);
            return;
        }
        const {calories_kcal, carbs_g, protein_g, fat_g} = result.totals;
        byId("meal-total-label").textContent = missing.size ? "Partial total" : "Estimated total";
        byId("meal-total-kcal").textContent = calories_kcal.toFixed(1);
        byId("meal-total-carbs").textContent = `${carbs_g.toFixed(1)} g`;
        byId("meal-total-protein").textContent = `${protein_g.toFixed(1)} g`;
        byId("meal-total-fat").textContent = `${fat_g.toFixed(1)} g`;
        byId("meal-summary").hidden = false;
        status("ingredient-status");
    } catch (error) {
        if (version === nutritionVersion) status("ingredient-status", error.message, true);
    }
});

async function analyzeIngredients(body, version) {
    let ingredients = [];
    let dishNames = [];
    let message = "";
    try {
        const response = await request("/api/v1/meal-ingredients", {method: "POST", body});
        ({dish_names: dishNames, ingredients} = await response.json());
        if (!ingredients.length) message = "No foods were suggested. Enter what you ate below.";
    } catch (error) {
        message = error.message;
    }
    if (version !== photoVersion) return;
    ingredientRows.replaceChildren();
    clearIngredientEstimate();
    byId("meal-dish-name").value = dishNames.join(" + ");
    if (ingredients.length) {
        ingredients.forEach(({name, grams}) => addIngredient(name, grams));
    } else {
        addIngredient();
    }
    ingredientForm.hidden = false;
    byId("photo-result").hidden = false;
    status("photo-status", message, !ingredients.length);
    if (ingredients.length) ingredientForm.requestSubmit();
}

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
