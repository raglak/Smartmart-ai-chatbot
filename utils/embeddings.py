"""
embeddings.py - Creates HuggingFace embeddings using all-MiniLM-L6-v2.
This lightweight model runs locally with no API key needed.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings


# Cache the embedding model across calls to avoid repeated loading
_EMBEDDING_MODEL: HuggingFaceEmbeddings | None = None


def get_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """
    Return a singleton HuggingFaceEmbeddings instance.

    The model is downloaded once and reused to keep memory low.

    Parameters
    ----------
    model_name : str – HuggingFace model identifier

    Returns
    -------
    HuggingFaceEmbeddings instance ready for use with FAISS
    """
    global _EMBEDDING_MODEL

    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    return _EMBEDDING_MODEL
