import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np

# Load processed corpus
corpus_path = (
    Path(__file__).parent
    / "data"
    / "nutrition_corpus.json"
)

with open(corpus_path, "r", encoding="utf-8") as f:
    corpus = json.load(f)

# Extract text
texts = [
    document["text"]
    for document in corpus
]

print("Total documents:", len(corpus))
print("Total texts:", len(texts))

print("\nSample text:")
print(texts[0])

# Load pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("Embedding shape:", embeddings.shape)
print("Embedding data type:", embeddings.dtype)

# Save embeddings
output_path = (
    Path(__file__).parent
    / "data"
    / "nutrition_embeddings.npy"
)

np.save(output_path, embeddings)

print("\nEmbeddings saved successfully!")
print("Saved to:", output_path)

# Verify saved embeddings
loaded_embeddings = np.load(output_path)

print("Loaded shape:", loaded_embeddings.shape)

print("Data consistency:",
      np.array_equal(embeddings, loaded_embeddings))