"""
retriever.py  –  SmartMart AI retrieval helpers.

Changes vs original
-------------------
* retrieve_with_scores()   – unchanged (already existed)
* retrieve_filtered()      – NEW: applies a similarity-score threshold so
                             only truly relevant chunks pass through.
* is_query_in_domain()     – NEW: lightweight keyword guard that rejects
                             obviously off-topic questions before they even
                             hit the vector store.
* SIMILARITY_THRESHOLD     – single constant to tune rejection sensitivity.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------

# FAISS returns L2 distance: lower = more similar.
# Chunks with distance > this value are considered irrelevant and dropped.
SIMILARITY_THRESHOLD: float = 1.0   # tighten (e.g. 0.8) for stricter filtering

# Keywords that signal an off-topic query.  Add more as needed.
_OFF_TOPIC_KEYWORDS: list[str] = [
    "iphone", "android", "samsung phone", "laptop", "macbook",
    "bitcoin", "crypto", "ethereum", "stock", "nse", "bse",
    "movie", "netflix", "series", "spotify", "music",
    "flight", "hotel", "travel", "visa", "passport",
    "cricket", "football", "sports score",
    "weather", "news", "politics",
]


# ---------------------------------------------------------------------------
# Domain restriction guard
# ---------------------------------------------------------------------------

def is_query_in_domain(query: str) -> bool:
    """
    Return False if the query clearly belongs to an off-topic domain.

    This is a lightweight first-pass filter. The LLM prompt acts as a
    second layer of defence, so this doesn't need to be exhaustive.

    Parameters
    ----------
    query : str – raw user question

    Returns
    -------
    bool  –  True = proceed to retrieval;  False = refuse immediately
    """
    q_lower = query.lower()
    for kw in _OFF_TOPIC_KEYWORDS:
        if kw in q_lower:
            return False
    return True


# ---------------------------------------------------------------------------
# Standard retriever (unchanged behaviour, used by build_chain)
# ---------------------------------------------------------------------------

def get_retriever(vectorstore: FAISS, k: int = 5) -> BaseRetriever:
    """
    Create a similarity-search retriever from a FAISS vector store.

    Parameters
    ----------
    vectorstore : FAISS
    k           : int – number of documents to retrieve per query

    Returns
    -------
    LangChain BaseRetriever
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    return retriever


# ---------------------------------------------------------------------------
# Raw search helpers
# ---------------------------------------------------------------------------

def retrieve_documents(
    vectorstore: FAISS,
    query: str,
    k: int = 5,
) -> list[Document]:
    """
    Perform a raw similarity search and return the top-k documents.
    No score filtering applied here – use retrieve_filtered() for that.
    """
    return vectorstore.similarity_search(query, k=k)


def retrieve_with_scores(
    vectorstore: FAISS,
    query: str,
    k: int = 5,
) -> list[tuple[Document, float]]:
    """
    Similarity search returning (document, L2_distance) pairs.
    Lower distance = more similar.
    """
    return vectorstore.similarity_search_with_score(query, k=k)


# ---------------------------------------------------------------------------
# Filtered retrieval  (NEW – core of hallucination prevention)
# ---------------------------------------------------------------------------

def retrieve_filtered(
    vectorstore: FAISS,
    query: str,
    k: int = 5,
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[list[Document], list[float], bool]:
    """
    Retrieve documents and discard any whose L2 distance exceeds *threshold*.

    Returns
    -------
    docs      : list[Document]  – relevant chunks that passed the filter
    scores    : list[float]     – corresponding distances (for UI display)
    has_context : bool          – False when nothing passed (trigger refusal)
    """
    raw = retrieve_with_scores(vectorstore, query, k=k)

    docs:   list[Document] = []
    scores: list[float]    = []

    for doc, score in raw:
        if score <= threshold:
            docs.append(doc)
            scores.append(round(float(score), 4))

    has_context = len(docs) > 0
    return docs, scores, has_context
