# NutriLens

## Run the Flask website

From the project root, start the Flask server in a Python environment with the recognition dependencies installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_a.txt
python -m backend.api_a
```

Open http://127.0.0.1:5001. Upload a meal photo, confirm the dish, and adjust the portion to estimate its nutrition. The same server also provides the existing [Member A API](docs/MEMBER_A_API.md).

### AI meal recommendations

Install the recommendation dependencies and set `OPENAI_API_KEY` in a local `config.py` file at the project root before starting Flask.

```bash
python -m pip install openai sentence-transformers
```

The first recommendation may download the embedding model. The question and any dietary preferences or recent meals entered in the form are sent to the model provider. The website also offers a sample recommendation without an API key.

### Meal image generation

Install the image model dependencies in the Flask environment and restart the server.

```bash
python -m pip install torch diffusers transformers accelerate
```

Click **Generate meal image** on the sample or AI-generated recommendation. The first request may download the Stable Diffusion weights. Generation uses CUDA when available and can take longer on CPU.

## Streamlit demo

From the project root, create a Python environment with Streamlit to view recommendations and upload JSON files.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install streamlit
python -m streamlit run dashboard.py
```

The dashboard starts with a sample recommendation. To display a recommendation from the nutrition pipeline, save its result as a JSON file and select **Upload a recommendation JSON file**. The file should contain one recommendation in this format.

```json
{
  "meal_name": "Tofu rice bowl",
  "ingredients": ["tofu", "rice", "broccoli"],
  "nutrition_advice": "Serve the tofu and rice with broccoli.",
  "image_prompt": "An overhead photo of a tofu rice bowl with broccoli."
}
```

### Optional image generation

To use **Generate meal image** locally, install these dependencies in the same environment and restart the dashboard.

```bash
python -m pip install torch diffusers transformers accelerate
```

The first generation may download the Stable Diffusion weights. The model uses CUDA when available and can take longer on CPU. If you generate images in Colab, install the image dependencies there and keep the local dashboard on Streamlit alone.
