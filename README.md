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

### 309-class dish recognition

To use the broader local CNN with **Identify one dish**, install the recognition dependencies above and run:

```bash
python scripts/setup_cwfood309.py
```

The setup script downloads the pinned [CWFood MobileNetV2 checkpoint](https://github.com/frotms/Chinese-and-Western-Food-Classification) and its ordered labels into a local, Git-ignored directory. Restart Flask after setup. If the checkpoint or PyTorch is missing, the website uses the existing 24-class CNN.

The website requests the broader model via `POST /api/v1/recognize?model=cwfood309&top_k=3`. Dishes without a nutrition entry remain visible in the candidate list. Use **Analyze ingredients** to estimate the meal from individual foods.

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
