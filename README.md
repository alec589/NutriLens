# NutriLens

## Run the Flask website

From the project root, start the Flask server in a Python environment with the recognition dependencies installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_a.txt
python -m backend.api_a
```

Open http://127.0.0.1:5001. In **Food Analysis**, upload a meal photo to automatically identify dishes and ingredients and estimate nutrition. You can edit the dish name, ingredients, and portions. Photo analysis uses OpenAI and requires the configuration below. The same server provides the [Member A API](docs/MEMBER_A_API.md).

### 309-class dish recognition

To use the local 309-class CNN through the recognition API, install the recognition dependencies above and run:

```bash
python scripts/setup_cwfood309.py
```

The setup script downloads the pinned [CWFood MobileNetV2 checkpoint](https://github.com/frotms/Chinese-and-Western-Food-Classification) and its ordered labels into a local, Git-ignored directory. Restart Flask after setup. If the checkpoint or PyTorch is missing, the recognition API uses the existing 24-class CNN.

Request the broader model via `POST /api/v1/recognize?model=cwfood309&top_k=3`. Candidates without a nutrition entry are included in the response.

### AI coach and meal recommendations

Set `OPENAI_API_KEY` in the environment or in a local `config.py` file at the project root before starting Flask. The Flask requirements include the OpenAI package for photo analysis and the AI coach. To enable meal recommendations, also install sentence-transformers.

```bash
python -m pip install sentence-transformers
```

The first recommendation may download the embedding model. The question and any dietary preferences or recent meals entered in the form are sent to the model provider. The website also offers a sample recommendation without an API key.

### Meal image generation

Install the image model dependencies in the Flask environment and restart the server.

```bash
python -m pip install torch diffusers transformers accelerate
```

Click **Generate meal image** on the sample or AI-generated recommendation. The first request may download the Stable Diffusion weights. Generation uses CUDA when available and can take longer on CPU.
