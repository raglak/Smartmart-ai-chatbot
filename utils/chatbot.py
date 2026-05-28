"""
chatbot.py  –  SmartMart AI core RAG logic  (Hybrid Query Routing edition)
==========================================================================

Changes in this version
-----------------------
* Hybrid routing added to ask_grounded():
    - Structured queries (price / category / rating / stock filters)
      are handled by pandas via query_router.handle_structured_query().
    - Semantic queries still flow through the full RAG pipeline unchanged.
* Everything else (SYSTEM_PROMPT, get_llm, build_chain, ask) is untouched.
* temperature=0, strict hallucination prevention, and domain refusal are
  all preserved exactly as before.
"""

import os
from langchain_groq import ChatGroq
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
import pandas as pd

from utils.retriever import get_retriever, retrieve_filtered, is_query_in_domain
from utils.query_router import classify_query, handle_structured_query


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REFUSAL_MSG = (
    "I could not find this information in the SmartMart database. "
    "I can only answer questions about products, prices, offers, and "
    "availability in our supermarket catalog. "
    "Please try asking about a specific product or category."
)

DOMAIN_REFUSAL_MSG = (
    "I'm SmartMart AI, your supermarket assistant! "
    "I can only help with questions about our product catalog — "
    "things like prices, offers, availability, nutrition, and recommendations. "
    "I'm not able to answer questions about {topic}. "
    "Is there anything from our supermarket I can help you with? 🛒"
)


# ---------------------------------------------------------------------------
# Strict context-only system prompt  (unchanged)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are SmartMart AI, a supermarket product assistant.

STRICT RULES — follow these without exception:
1. Answer ONLY using information from the CONTEXT section below.
2. NEVER use your general knowledge or training data to answer.
3. If the context does not contain enough information to answer the question,
   respond EXACTLY with:
   "I could not find this information in the SmartMart database."
4. Do NOT guess, infer, or fabricate product details, prices, or availability.
5. Do NOT answer questions unrelated to the supermarket product catalog
   (e.g. phones, cryptocurrency, movies, flights, general knowledge).
   For such questions respond:
   "I'm SmartMart AI. I can only answer questions about our supermarket products."

When you DO have relevant context:
- Mention product names, prices (₹), brands, ratings, and offers accurately.
- Highlight deals and stock status.
- Suggest alternatives only if they appear in the context.
- Use emojis sparingly (🛒 🏷️ ⭐ 💰).

CONTEXT (retrieved from supermarket database):
{context}

CHAT HISTORY:
{chat_history}

CUSTOMER QUESTION: {question}

SmartMart AI Answer (from context only):"""

QA_PROMPT = PromptTemplate(
    template=SYSTEM_PROMPT,
    input_variables=["context", "chat_history", "question"],
)


# ---------------------------------------------------------------------------
# LLM setup  (unchanged)
# ---------------------------------------------------------------------------

def get_llm(
    api_key: str,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.0,
) -> ChatGroq:
    """
    Initialise the Groq LLM.
    temperature=0 keeps the model grounded in retrieved context.
    """
    return ChatGroq(
        api_key=api_key,
        model_name=model,
        temperature=temperature,
        max_tokens=1024,
    )


# ---------------------------------------------------------------------------
# Chain builder  (unchanged)
# ---------------------------------------------------------------------------

def build_chain(
    vectorstore: FAISS,
    api_key: str,
    k: int = 5,
    model: str = "llama-3.1-8b-instant",
) -> ConversationalRetrievalChain:
    """
    Build a ConversationalRetrievalChain with memory.
    Interface is unchanged — called exactly as before from app.py.
    """
    llm       = get_llm(api_key, model, temperature=0.0)
    retriever = get_retriever(vectorstore, k=k)

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=10,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        verbose=False,
    )
    return chain


# ---------------------------------------------------------------------------
# Basic ask  (unchanged)
# ---------------------------------------------------------------------------

def ask(chain: ConversationalRetrievalChain, question: str) -> dict:
    """Send a question to the chain and return the raw result dict."""
    return chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# Grounded ask  –  now with HYBRID QUERY ROUTING
# ---------------------------------------------------------------------------

def ask_grounded(
    chain: ConversationalRetrievalChain,
    vectorstore: FAISS,
    question: str,
    score_threshold: float = 1.0,
    k: int = 5,
    df: pd.DataFrame = None,          # NEW: pass the product DataFrame for structured queries
) -> dict:
    """
    Hallucination-resistant question answering with hybrid query routing.

    Routing pipeline
    ----------------
    0. Classify query → 'structured' or 'semantic'

    If STRUCTURED (price / category / rating / stock filter):
        → Skip RAG entirely; answer directly with pandas filtering.
        → Always returns real data — never a false refusal.

    If SEMANTIC (recommendations, nutrition, comparisons, etc.):
        1. Domain check  – reject off-topic questions.
        2. Score-filtered retrieval – drop chunks above score_threshold.
        3. Empty-context guard – refuse if nothing survived filtering.
        4. LLM call – only reached when relevant context exists.

    Parameters
    ----------
    chain            : ConversationalRetrievalChain
    vectorstore      : FAISS
    question         : str
    score_threshold  : float  – L2 distance cut-off (lower = stricter)
    k                : int    – number of chunks to retrieve
    df               : pd.DataFrame | None  – product catalog for structured queries

    Returns
    -------
    dict
        answer       : str
        source_docs  : list[Document]
        scores       : list[float]
        refused      : bool
        refusal_type : str | None
        query_type   : 'structured' | 'semantic'
    """

    # ── Step 0: classify the query ───────────────────────────────────────
    query_type = classify_query(question)

    # ── BRANCH A: Structured query → pandas filtering ────────────────────
    if query_type == "structured":
        # If df was not passed, fall back to semantic (graceful degradation)
        if df is None or df.empty:
            query_type = "semantic"
        else:
            result = handle_structured_query(df, question)
            result["query_type"] = "structured"
            return result

    # ── BRANCH B: Semantic query → RAG pipeline ──────────────────────────

    # Step 1: domain restriction
    if not is_query_in_domain(question):
        return {
            "answer":       DOMAIN_REFUSAL_MSG.format(topic="that topic"),
            "source_docs":  [],
            "scores":       [],
            "refused":      True,
            "refusal_type": "domain",
            "query_type":   "semantic",
        }

    # Step 2: similarity-score-filtered retrieval
    try:
        docs, scores, has_context = retrieve_filtered(
            vectorstore, question, k=k, threshold=score_threshold
        )
    except Exception as exc:
        return {
            "answer":       f"⚠️ Retrieval error: {exc}",
            "source_docs":  [],
            "scores":       [],
            "refused":      True,
            "refusal_type": "error",
            "query_type":   "semantic",
        }

    # Step 3: empty-context guard
    if not has_context:
        return {
            "answer":       REFUSAL_MSG,
            "source_docs":  [],
            "scores":       [],
            "refused":      True,
            "refusal_type": "no_context",
            "query_type":   "semantic",
        }

    # Step 4: LLM chain call
    try:
        result      = chain.invoke({"question": question})
        answer      = result.get("answer", REFUSAL_MSG)
        chain_docs  = result.get("source_documents", docs)
    except Exception as exc:
        return {
            "answer":       f"⚠️ LLM error: {exc}",
            "source_docs":  docs,
            "scores":       scores,
            "refused":      True,
            "refusal_type": "error",
            "query_type":   "semantic",
        }

    return {
        "answer":       answer,
        "source_docs":  chain_docs,
        "scores":       scores,
        "refused":      False,
        "refusal_type": None,
        "query_type":   "semantic",
    }
