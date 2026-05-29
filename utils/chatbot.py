"""
chatbot.py  –  SmartMart AI core RAG logic.

Changes vs original
-------------------
* SYSTEM_PROMPT   – rewritten to be strictly context-only; instructs the LLM
                    to refuse questions not covered by the retrieved context.
* get_llm()       – temperature now defaults to 0 (deterministic / factual).
* build_chain()   – unchanged interface; temperature passed through.
* ask()           – unchanged interface.
* ask_grounded()  – NEW: wraps retrieval + score filtering + domain check
                    before calling the chain.  Returns a richer dict that
                    includes `source_docs`, `scores`, and `refused` flag so
                    the UI can show explainability info.
"""

import os
from langchain_groq import ChatGroq
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS

from utils.retriever import get_retriever, retrieve_filtered, is_query_in_domain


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
# Strict context-only system prompt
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
# LLM setup
# ---------------------------------------------------------------------------

def get_llm(
    api_key: str,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.0,          # 0 = fully deterministic / factual
) -> ChatGroq:
    """
    Initialise the Groq LLM.

    temperature=0 eliminates creative variance so the model stays
    grounded in the retrieved context rather than hallucinating details.
    """
    return ChatGroq(
        api_key=api_key,
        model_name=model,
        temperature=temperature,
        max_tokens=1024,
    )


# ---------------------------------------------------------------------------
# Chain builder  (interface unchanged)
# ---------------------------------------------------------------------------

def build_chain(
    vectorstore: FAISS,
    api_key: str,
    k: int = 5,
    model: str = "llama-3.1-8b-instant",
) -> ConversationalRetrievalChain:
    """
    Build a ConversationalRetrievalChain with memory.

    Parameters
    ----------
    vectorstore : FAISS  – the built vector store
    api_key     : str    – Groq API key
    k           : int    – number of docs to retrieve
    model       : str    – Groq model name

    Returns
    -------
    ConversationalRetrievalChain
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
# Basic ask  (interface unchanged – still works for simple calls)
# ---------------------------------------------------------------------------

def ask(chain: ConversationalRetrievalChain, question: str) -> dict:
    """
    Send a question to the chain and return the raw result dict.

    Returns
    -------
    dict with keys: 'answer', 'source_documents'
    """
    return chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# Grounded ask  (NEW – preferred entry point for the UI)
# ---------------------------------------------------------------------------

def ask_grounded(
    chain: ConversationalRetrievalChain,
    vectorstore: FAISS,
    question: str,
    score_threshold: float = 1.5,   # raised: semantic queries need looser threshold
    k: int = 5,
) -> dict:
    """
    Hallucination-resistant question answering.

    Pipeline
    --------
    1. Domain check  – reject off-topic questions immediately.
    2. Filtered retrieval – fetch docs; drop chunks above score_threshold.
    3. Empty-context guard – refuse if nothing survived filtering.
    4. LLM call – only reached when relevant context exists.

    Parameters
    ----------
    chain            : ConversationalRetrievalChain
    vectorstore      : FAISS  – needed for score-filtered pre-check
    question         : str
    score_threshold  : float  – L2 distance cut-off (lower = stricter)
    k                : int    – number of chunks to retrieve

    Returns
    -------
    dict
        answer       : str            – final response text
        source_docs  : list[Document] – chunks used (empty if refused)
        scores       : list[float]    – distances for each chunk
        refused      : bool           – True when a refusal was triggered
        refusal_type : str            – 'domain' | 'no_context' | None
    """

    # ── Step 1: similarity-score-filtered retrieval ───────────────────────
    # (Domain check is done upstream in query_router.classify_query)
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
        }

    # ── Step 3: empty-context guard ─────────────────────────────────────
    if not has_context:
        return {
            "answer":       REFUSAL_MSG,
            "source_docs":  [],
            "scores":       [],
            "refused":      True,
            "refusal_type": "no_context",
        }

    # ── Step 4: call the LLM chain ──────────────────────────────────────
    try:
        result = chain.invoke({"question": question})
        answer = result.get("answer", REFUSAL_MSG)
        # Chain's own source docs (may differ slightly from our filtered set)
        chain_docs = result.get("source_documents", docs)
    except Exception as exc:
        return {
            "answer":       f"⚠️ LLM error: {exc}",
            "source_docs":  docs,
            "scores":       scores,
            "refused":      True,
            "refusal_type": "error",
        }

    return {
        "answer":       answer,
        "source_docs":  chain_docs,
        "scores":       scores,
        "refused":      False,
        "refusal_type": None,
    }
