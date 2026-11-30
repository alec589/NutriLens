import json
import numpy as np
from pathlib import Path

# Small curated knowledge base used by the retriever (general nutrition guidance, not medical advice).
nutrition_knowledge = [
    "Chicken, eggs, fish, tofu, and beans are good sources of protein.",
    "Whole grains such as oats and brown rice provide dietary fiber and carbohydrates.",
    "Avocados, nuts, and olive oil contain unsaturated fats.",
    "Milk, yogurt, cheese, and fortified soy milk are common sources of calcium.",
    "Fruits and vegetables provide vitamins, minerals, and dietary fiber.",
    "A balanced meal should include protein, carbohydrates, healthy fats, and vegetables.",
    "Leafy greens, lentils, and red meat provide iron; vitamin C helps the body absorb plant iron.",
    "Fatty fish such as salmon and sardines provide omega-3 fatty acids.",
    "Fried foods, sugary drinks, and processed meats are best limited because they are high in added sugar, sodium, or saturated fat.",
    "Eating protein and fiber at each meal helps with fullness and steadier blood sugar.",
    "Vegetarian meals can reach high protein with tofu, tempeh, lentils, chickpeas, Greek yogurt, and eggs.",
    "A lighter dinner can combine lean protein, plenty of vegetables, and a small portion of whole grains.",
    "Eating a variety of colorful vegetables across the week covers a wider range of vitamins and antioxidants.",
    "High sodium intake is common in restaurant and packaged foods; fresh ingredients and herbs lower it.",
    "After a heavy or high-fat meal, balance the day with vegetables, lean protein, and water rather than skipping meals.",
]

# Define data directory
data_dir = (
    Path(__file__).parent
    / "corpus"
    / "data"
)


def load_corpus():

    corpus_path = data_dir / "nutrition_corpus.json"

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    return corpus


def load_embeddings():

    embeddings_path = data_dir / "nutrition_embeddings.npy"

    embeddings = np.load(embeddings_path)

    return embeddings

if __name__ == "__main__":

    corpus = load_corpus()

    embeddings = load_embeddings()

    print("Number of chunks:", len(corpus))
    print("Embedding shape:", embeddings.shape)

    print("Number of rows matches:",
          len(corpus) == embeddings.shape[0])

    print("Sample document:")
    print(corpus[0])