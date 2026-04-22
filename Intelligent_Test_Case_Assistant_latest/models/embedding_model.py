from sentence_transformers import SentenceTransformer

def load_embedding_model():
    """Load the sentence transformer model for generating embeddings."""
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedding_model()
