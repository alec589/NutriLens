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

### AI coach and meal recommendations

Set `OPENAI_API_KEY` in the environment or in a local `config.py` file at the project root before starting Flask. The AI coach requires the OpenAI package. Meal recommendations also require sentence-transformers.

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
