"""
chunking.py - Splits documents into overlapping chunks using
RecursiveCharacterTextSplitter for better semantic retrieval.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """
    Split a list of LangChain Documents into smaller chunks.

    Parameters
    ----------
    documents    : list[Document] – raw documents from the loader
    chunk_size   : int  – maximum characters per chunk (default 1000)
    chunk_overlap: int  – overlap between consecutive chunks (default 200)

    Returns
    -------
    list[Document] – chunked documents (metadata is preserved)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    return chunks
