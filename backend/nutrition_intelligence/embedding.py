from threading import Lock

MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_lock = Lock()


def get_model():
    """Load the sentence-embedding model on first use (shared by the retriever and the food matcher)."""
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(MODEL_NAME)
        return _model

# encode() can encapsulate tokenization, embedding and normalization
def get_embedding(text):
    return get_model().encode(text)
