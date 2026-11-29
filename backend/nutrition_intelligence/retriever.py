from .embedding import get_embedding
from .knowledge_base import nutrition_knowledge
from sklearn.metrics.pairwise import cosine_similarity

_document_embeddings = None


def retrieve(question, top_k=3):
    """Return the top_k knowledge-base passages most similar to the question."""
    global _document_embeddings
    if _document_embeddings is None:
        _document_embeddings = get_embedding(nutrition_knowledge)

    scores = cosine_similarity([get_embedding(question)], _document_embeddings)[0]
    return [
        {"text": nutrition_knowledge[i], "score": float(scores[i])}
        for i in scores.argsort()[::-1][:top_k]
    ]


if __name__ == "__main__":
    for result in retrieve(input("Enter your question: ")):
        print("Document:", result["text"])
        print("Score:", result["score"])
        print()
