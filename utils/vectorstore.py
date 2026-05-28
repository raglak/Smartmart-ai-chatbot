"""
vectorstore.py - Creates and manages the FAISS vector store.
Supports building from scratch and loading a persisted index.
"""

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from utils.embeddings import get_embeddings


# Default local path to persist the FAISS index
FAISS_INDEX_PATH = "faiss_index"


def build_vectorstore(
    documents: list[Document],
    persist_path: str = FAISS_INDEX_PATH,
) -> FAISS:
    """
    Build a FAISS vector store from a list of documents and save it locally.

    Parameters
    ----------
    documents    : list[Document] – chunked documents
    persist_path : str  – directory to save the FAISS index

    Returns
    -------
    FAISS vector store instance
    """
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)

    # Save index to disk for reuse
    vectorstore.save_local(persist_path)

    return vectorstore


def load_vectorstore(persist_path: str = FAISS_INDEX_PATH) -> FAISS | None:
    """
    Load a previously saved FAISS index from disk.

    Returns None if the index does not exist.
    """
    index_file = Path(persist_path) / "index.faiss"
    if not index_file.exists():
        return None

    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        persist_path,
        embeddings,
        allow_dangerous_deserialization=True,  # safe for local files we created
    )
    return vectorstore


def get_or_build_vectorstore(
    documents: list[Document] | None = None,
    persist_path: str = FAISS_INDEX_PATH,
    force_rebuild: bool = False,
) -> FAISS:
    """
    Convenience function: load existing index or build a new one.

    Parameters
    ----------
    documents    : list[Document] – required when building from scratch
    persist_path : str  – local FAISS directory
    force_rebuild: bool – force rebuilding even if index exists

    Returns
    -------
    FAISS vector store
    """
    if not force_rebuild:
        existing = load_vectorstore(persist_path)
        if existing is not None:
            return existing

    if documents is None:
        raise ValueError("Documents must be provided to build a new vector store.")

    return build_vectorstore(documents, persist_path)
