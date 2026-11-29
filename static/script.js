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

function showAdvice(estimate) {
    // Stage ④ entry: open the AI coach tab and recommend a next meal for this analysed meal.
    // The form fields are left untouched so the user's own typing is never mixed with this text.
    document.querySelector('[aria-controls="coach-mode"]').click();
    requestRecommendation(adviceQuestion(estimate), adviceLine(estimate), `Based on: ${estimate.dish_name || "your meal"}`);
}

// A question that reflects THIS meal's calories and macro balance, so the advice differs per meal.
function adviceQuestion({dish_name, totals}) {
    const macroKcal = totals.carbs_g * 4 + totals.protein_g * 4 + totals.fat_g * 9 || 1;
    const pct = (kcal) => Math.round((kcal / macroKcal) * 100);
    return `I just ate ${dish_name || "a meal"} (about ${Math.round(totals.calories_kcal)} kcal: ` +
        `${pct(totals.carbs_g * 4)}% carbs, ${pct(totals.protein_g * 4)}% protein, ${pct(totals.fat_g * 9)}% fat). ` +
        "What single meal should I eat next to balance what I was missing?";
}

function adviceLine({dish_name, items, totals}) {
    const foods = items.map((i) => `${i.name} ${i.grams} g`).join(", ");
    return `${dish_name} (${foods}): about ${totals.calories_kcal} kcal, ${totals.protein_g} g protein, ${totals.carbs_g} g carbs, ${totals.fat_g} g fat`;
}

// Renders an LLM estimate ({dish_name, items, totals, notes}) as a result card.
function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function renderEstimate(container, data) {
    if (!data.estimate) {
        const note = el("p", "status", data.estimate_error || "No estimate available.");
        note.dataset.error = "true";
        container.replaceChildren(note);
        return;
    }
    const {dish_name, items, totals, notes} = data.estimate;
    const card = el("section", "result-card");
    card.append(el("p", "result-dish", dish_name || "Meal estimate"));

    const energy = el("p", "result-energy");
    energy.append(el("span", "result-kcal", String(Math.round(totals.calories_kcal))), el("span", "result-unit", "kcal"));
    card.append(energy);

    const macros = el("div", "result-macros");
    [["Carbs", totals.carbs_g, "carbs"], ["Protein", totals.protein_g, "protein"], ["Fat", totals.fat_g, "fat"]].forEach(([label, grams, kind]) => {
        const tile = el("div", "result-macro");
        tile.append(el("span", "", label), el("strong", kind, `${Math.round(grams)}g`));
        macros.append(tile);
    });
    card.append(macros);

    if (items.length) {
        card.append(el("h4", "result-heading", "What we found"));
        const list = el("ul", "result-items");
        items.forEach((item) => {
            const row = el("li");
            row.append(el("span", "", `${item.name} · ${Math.round(item.grams)}g`), el("strong", "", `${Math.round(item.calories_kcal)} kcal`));
            list.append(row);
        });
        card.append(list);
    }
    if (notes) card.append(el("small", "result-note", notes));

    const parts = [card];
    if (items.length) {
        const advice = el("button", "nl-cta", "Get meal advice & image");
        advice.type = "button";
        advice.addEventListener("click", () => showAdvice(data.estimate));
        parts.push(advice, saveControls(data.estimate));
    }
    container.replaceChildren(...parts);
}

function saveControls(estimate) {
    const wrap = el("div", "save-row");
    const type = document.createElement("select");
    type.setAttribute("aria-label", "Meal type");
    ["breakfast", "lunch", "dinner", "snack"].forEach((name) => type.append(new Option(name, name)));
    const save = document.createElement("button");
    save.type = "button";
    save.className = "secondary-action";
    save.textContent = "Save to meal log";
    const message = document.createElement("small");
    save.addEventListener("click", async () => {
        save.disabled = true;
        message.textContent = "Saving…";
        try {
            await post("/api/v1/meals/from-estimate", {estimate, meal_type: type.value});
            message.textContent = "Saved.";
        } catch (error) {
            message.textContent = error.message;
            save.disabled = false;
        }
    });
    wrap.append(type, save, message);
    return wrap;
}

function nutritionText(v) {
    return `${v.calories_kcal} kcal · ${v.carbs_g} g carbs · ${v.protein_g} g protein · ${v.fat_g} g fat`;
}

// ② Text path: BERT match -> LLM estimate
const textMealForm = byId("text-meal-form");
const textMealButton = textMealForm.querySelector("button");
textMealForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (textMealButton.disabled) return;
    const food = byId("typed-food");
    const portion = byId("typed-grams");
    if (!food.value.trim()) {
        showFieldError(food, "text-meal-status", "Enter the name of the food you ate.");
        return;
    }
    const grams = portion.value === "" ? null : portion.valueAsNumber;
    if (grams !== null && !(grams > 0)) {
        showFieldError(portion, "text-meal-status", "Portion must be a positive number of grams.");
        return;
    }
    textMealButton.disabled = true;
    status("text-meal-status", "Matching your food and estimating nutrition…");
    byId("text-estimate").replaceChildren();
    try {
        const response = await post("/api/v1/analyze/text", {text: food.value.trim(), grams});
        const data = await response.json();
        const match = data.match ? `Matched standard food: ${data.match.name} (${data.match.method}, score ${data.match.score}).` : "No standard food matched; the AI estimated from your text.";
        status("text-meal-status", match);
        renderEstimate(byId("text-estimate"), data);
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

// ① Photo path: CNN -> LLM estimate
const photoDropZone = byId("photo-drop-zone");
const photoInput = byId("meal-photo");
const cnnCandidates = byId("cnn-candidates");
let currentPhoto;
let photoUrl;
let photoVersion = 0;

async function analyzePhoto(dish) {
    const version = ++photoVersion;
    const body = new FormData();
    body.append("image", currentPhoto);
    if (dish) body.append("dish", dish);
    status("photo-status", dish ? `Re-estimating as “${dish}”…` : "Identifying your meal with the CNN, then estimating portion and calories…");
    byId("photo-estimate").replaceChildren();
    try {
        const data = await (await request("/api/v1/analyze/photo", {method: "POST", body})).json();
        if (version !== photoVersion) return;
        cnnCandidates.replaceChildren(...data.candidates.map((candidate) => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "secondary-action";
            button.setAttribute("aria-pressed", String(candidate.name === data.chosen));  // chosen is only set when the user forced a dish
            button.textContent = `${candidate.name} ${Math.round(candidate.confidence * 100)}%`;
            button.addEventListener("click", () => analyzePhoto(candidate.name));
            return button;
        }));
        status("photo-status", data.low_confidence
            ? "The CNN is not sure about this dish. Pick another suggestion if it is wrong."
            : "Not right? Click another suggestion to re-estimate.");
        renderEstimate(byId("photo-estimate"), data);
    } catch (error) {
        if (version === photoVersion) status("photo-status", error.message, true);
    }
}

function selectPhoto(file) {
    if (!file) return;
    photoVersion++;
    currentPhoto = undefined;
    byId("photo-result").hidden = true;
    cnnCandidates.replaceChildren();
    byId("photo-estimate").replaceChildren();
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
    currentPhoto = file;
    analyzePhoto();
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

async function requestRecommendation(question, foodLog, source = "AI-generated recommendation") {
    if (recommendationButton.disabled) return;
    recommendationButton.disabled = true;
    status("recommendation-status", "Building your recommendation…");
    try {
        const response = await post("/api/v1/recommendations", {question, food_log: foodLog});
        showRecommendation(await response.json(), source);
        status("recommendation-status");
    } catch (error) {
        status("recommendation-status", error.message, true);
    } finally {
        recommendationButton.disabled = false;
    }
}

recommendationForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = byId("question");
    if (!question.value.trim()) {
        showFieldError(question, "recommendation-status", "Enter what you would like to eat.");
        return;
    }
    requestRecommendation(question.value.trim(), byId("food-log").value);
});

imageButton.addEventListener("click", async () => {
    const version = ++imageVersion;
    imageButton.disabled = true;
    const started = Date.now();
    const tick = () => status("image-status", `Generating your meal image… ${Math.round((Date.now() - started) / 1000)}s (the first image also loads the model; this can take a few minutes)`);
    tick();
    const timer = setInterval(tick, 1000);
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
        clearInterval(timer);
        if (version === imageVersion) imageButton.disabled = false;
    }
});

showRecommendation({
    meal_name: "Tofu rice bowl",
    ingredients: ["tofu", "rice", "broccoli"],
    nutrition_advice: "Serve the tofu and rice with broccoli for extra fiber.",
    image_prompt: "An overhead photo of a tofu rice bowl with broccoli.",
}, "Sample recommendation");
