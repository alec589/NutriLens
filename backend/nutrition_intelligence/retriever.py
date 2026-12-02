from .embedding import get_embedding
from .knowledge_base import load_corpus, load_embeddings
from sklearn.metrics.pairwise import cosine_similarity

#load corpus and embedding, for reuse
corpus = load_corpus()
document_embeddings = load_embeddings()

#calculate cosine similarity, choose top3
def retrieve(question, top_k=3):

    query_embedding = get_embedding(question)

    similarities = cosine_similarity(
        [query_embedding],
        document_embeddings
    )

    scores = similarities[0]

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "chunk_id": corpus[index]["chunk_id"],
            "document_id": corpus[index]["document_id"],
            "title": corpus[index]["title"],
            "text": corpus[index]["text"],
            "score": float(scores[index])
        })

    return results


if __name__ == "__main__":

    question = input("Enter your question: ")

    results = retrieve(question)

    for result in results:

        print("\nDocument ID:", result["document_id"])

        print("Title:", result["title"])

        print("Score:", result["score"])

        print("Text:", result["text"])