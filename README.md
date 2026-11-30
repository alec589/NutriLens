# NutriLens

## Run the Flask website

From the project root, start the Flask server in a Python environment with the dependencies installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_a.txt
python -m backend.api_a
```

Open http://127.0.0.1:5001.

### How the pipeline works

```
Photo → CNN recognition ──────┐
                               ├─→ LLM nutrition estimation
Text  → Sentence-BERT matching ┘

User question + dietary preferences
              ↓
Sentence-BERT retrieval (NFCorpus)
              ↓
LLM meal recommendation + References
              ↓
Stable Diffusion meal image
```

| Stage | Code | API |
|---|---|---|
| CNN | `backend/food_recognition/classifier.py` | `POST /api/v1/analyze/photo` |
| BERT match | `backend/nutrition_intelligence/food_matcher.py` | `POST /api/v1/analyze/text` |
| LLM estimate | `backend/nutrition_intelligence/estimator.py` | Called by the two routes above |
| BERT retrieval | `backend/nutrition_intelligence/retriever.py` | Called by RAG |
| RAG + LLM advice | `backend/nutrition_intelligence/rag_pipeline.py` | `POST /api/v1/recommendations` |
| Diffusion | `backend/meal_generation/diffusion.py` | `POST /api/v1/meal-image` |

`backend/pipeline.py` wires stages ①②③ together. If the LLM key is missing, the photo route still returns the CNN suggestions. The same server also provides the [Member A API](docs/MEMBER_A_API.md).

### CNN weights

The CNN (stage ①) uses the 309-class CWFood model. Its weights are already in the repo; to re-download them:

```bash
python scripts/setup_cwfood309.py
```

The script downloads the pinned [CWFood MobileNetV2 checkpoint](https://github.com/frotms/Chinese-and-Western-Food-Classification) and its labels into a local, Git-ignored directory. Restart Flask afterwards.

### AI coach and meal recommendations

Set `OPENAI_API_KEY` in the environment or in a local `config.py` file at the project root before starting Flask. The Flask requirements include the OpenAI package for photo analysis and the AI coach. Optionally set `NUTRILENS_LLM_MODEL` to choose the OpenAI model. `sentence-transformers` (included in the requirements) powers the BERT food matcher and recommendation retrieval.

The first recommendation may download the embedding model. The question and any dietary preferences or recent meals entered in the form are sent to the model provider. The website also offers a sample recommendation without an API key.

### Nutrition knowledge base and RAG

NutriLens uses [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) as its nutrition knowledge base.

- Original documents: 3,633
- Documents after deduplication: 3,593
- Text chunks: 8,419
- Embedding dimensions: 384

Sentence-BERT retrieves the top 3 relevant passages using cosine similarity. The LLM combines the retrieved knowledge with user input to generate personalized meal recommendations.

Retrieved document titles and similarity scores are displayed in the UI.

### Meal image generation

Install the image model dependencies in the Flask environment and restart the server.

```bash
python -m pip install -r requirements_a.txt   # already includes torch, diffusers, transformers, accelerate
```

Click **Generate meal image** on the sample or AI-generated recommendation. The first request may download the Stable Diffusion weights. Generation uses CUDA when available and can take longer on CPU.
