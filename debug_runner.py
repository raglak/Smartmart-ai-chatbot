"""
debug_runner.py - Full end-to-end debug test for SmartMart AI
Run: python debug_runner.py
"""

import sys
import os
import traceback

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, ".")

# Load .env FIRST before anything else
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

PASS = "  [PASS]"
FAIL = "  [FAIL]"
INFO = "  [INFO]"

results = []

def test(name, fn):
    try:
        result = fn()
        msg = f"{PASS} {name}"
        if result:
            msg += f" -> {result}"
        print(msg)
        results.append(("PASS", name))
    except Exception as e:
        print(f"{FAIL} {name}")
        print(f"         Error: {e}")
        traceback.print_exc()
        results.append(("FAIL", name, str(e)))

print("\n" + "="*60)
print("  SmartMart AI -- Full Debug Runner")
print("="*60)

# ── 1. Environment ─────────────────────────────────────────────
print("\n[1] Environment")

def check_env():
    key = os.getenv("GROQ_API_KEY", "")
    assert key, "GROQ_API_KEY is empty — check .env file"
    return f"Key starts with: {key[:12]}..."

test("GROQ_API_KEY loaded from .env", check_env)

def check_csv():
    assert os.path.exists("data/supermarket_products.csv"), "CSV file missing"
    import pandas as pd
    df = pd.read_csv("data/supermarket_products.csv")
    assert len(df) > 0, "CSV is empty"
    return f"{len(df)} rows, {len(df.columns)} columns"

test("Sample CSV exists and readable", check_csv)

# ── 2. Imports ─────────────────────────────────────────────────
print("\n[2] Module Imports")

def check_langchain_core():
    from langchain_core.documents import Document
    from langchain_core.prompts import PromptTemplate
    from langchain_core.retrievers import BaseRetriever
    return "langchain_core OK"
test("langchain_core imports", check_langchain_core)

def check_langchain_text_splitters():
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return "langchain_text_splitters OK"
test("langchain_text_splitters import", check_langchain_text_splitters)

def check_langchain_classic():
    from langchain_classic.chains import ConversationalRetrievalChain
    from langchain_classic.memory import ConversationBufferWindowMemory
    return "langchain_classic OK"
test("langchain_classic imports", check_langchain_classic)

def check_langchain_community():
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    return "langchain_community OK"
test("langchain_community imports", check_langchain_community)

def check_groq():
    from langchain_groq import ChatGroq
    return "langchain_groq OK"
test("langchain_groq import", check_groq)

def check_faiss():
    import faiss
    return f"FAISS v{faiss.__version__}"
test("FAISS import", check_faiss)

def check_sentence_transformers():
    from sentence_transformers import SentenceTransformer
    return "sentence_transformers OK"
test("sentence_transformers import", check_sentence_transformers)

# ── 3. Utils Modules ───────────────────────────────────────────
print("\n[3] Utils Modules")

def check_data_loader():
    from utils.data_loader import load_documents
    df, docs = load_documents("data/supermarket_products.csv")
    assert df is not None and len(df) > 0
    assert len(docs) > 0
    sample = docs[0].page_content[:60].replace("\n", " ")
    return f"{len(docs)} docs | sample: '{sample}...'"
test("utils.data_loader -- load_documents()", check_data_loader)

def check_chunking():
    from utils.data_loader import load_documents
    from utils.chunking import chunk_documents
    _, docs = load_documents("data/supermarket_products.csv")
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= len(docs)
    return f"{len(chunks)} chunks from {len(docs)} docs"
test("utils.chunking -- chunk_documents()", check_chunking)

def check_embeddings():
    from utils.embeddings import get_embeddings
    emb = get_embeddings()
    assert emb is not None
    vec = emb.embed_query("healthy breakfast")
    assert len(vec) > 0
    return f"Embedding dim={len(vec)}"
test("utils.embeddings -- get_embeddings() + embed_query()", check_embeddings)

def check_vectorstore_build():
    from utils.data_loader import load_documents
    from utils.chunking import chunk_documents
    from utils.vectorstore import build_vectorstore
    _, docs = load_documents("data/supermarket_products.csv")
    chunks = chunk_documents(docs)
    vs = build_vectorstore(chunks, persist_path="faiss_index_debug")
    assert vs is not None
    return "FAISS index built and saved to faiss_index_debug/"
test("utils.vectorstore -- build_vectorstore()", check_vectorstore_build)

def check_vectorstore_load():
    from utils.vectorstore import load_vectorstore
    vs = load_vectorstore("faiss_index_debug")
    assert vs is not None
    return "FAISS index loaded from disk"
test("utils.vectorstore -- load_vectorstore()", check_vectorstore_load)

def check_retriever():
    from utils.vectorstore import load_vectorstore
    from utils.retriever import retrieve_documents, retrieve_with_scores
    vs = load_vectorstore("faiss_index_debug")
    docs = retrieve_documents(vs, "healthy breakfast", k=3)
    assert len(docs) > 0
    scored = retrieve_with_scores(vs, "cheap snacks", k=3)
    assert len(scored) > 0
    top_name = docs[0].metadata.get("product_name", "Unknown")
    return f"Top result: '{top_name}' | score: {scored[0][1]:.4f}"
test("utils.retriever -- retrieve_documents() + scores", check_retriever)

def check_recommendation():
    from utils.vectorstore import load_vectorstore
    from utils.recommendation import (
        get_product_recommendations, get_offers,
        filter_by_budget, get_top_rated
    )
    import pandas as pd
    vs = load_vectorstore("faiss_index_debug")
    recs = get_product_recommendations(vs, "protein rich food", k=4)
    assert isinstance(recs, list)
    df = pd.read_csv("data/supermarket_products.csv")
    offers = get_offers(df)
    budget = filter_by_budget(df, 100)
    top = get_top_rated(df, 5)
    return (f"Recs={len(recs)}, Offers={len(offers)}, "
            f"Under-100={len(budget)}, TopRated={len(top)}")
test("utils.recommendation -- all functions", check_recommendation)

# ── 4. Groq LLM + Chain ────────────────────────────────────────
print("\n[4] Groq LLM + RAG Chain")

def check_groq_llm():
    from utils.chatbot import get_llm
    key = os.getenv("GROQ_API_KEY")
    llm = get_llm(key)
    assert llm is not None
    return f"ChatGroq ready (model={llm.model_name})"
test("utils.chatbot -- get_llm()", check_groq_llm)

def check_build_chain():
    from utils.vectorstore import load_vectorstore
    from utils.chatbot import build_chain
    key = os.getenv("GROQ_API_KEY")
    vs = load_vectorstore("faiss_index_debug")
    chain = build_chain(vs, key)
    assert chain is not None
    return "ConversationalRetrievalChain built OK"
test("utils.chatbot -- build_chain()", check_build_chain)

def check_live_ask():
    from utils.vectorstore import load_vectorstore
    from utils.chatbot import build_chain, ask
    key = os.getenv("GROQ_API_KEY")
    vs = load_vectorstore("faiss_index_debug")
    chain = build_chain(vs, key)
    result = ask(chain, "What healthy breakfast products do you have?")
    answer = result.get("answer", "")
    assert len(answer) > 20, f"Answer too short: '{answer}'"
    sources = result.get("source_documents", [])
    return f"Answer({len(answer)} chars), Sources={len(sources)} | '{answer[:80]}...'"
test("utils.chatbot -- ask() [LIVE Groq API call]", check_live_ask)

# ── 5. Summary ─────────────────────────────────────────────────
print("\n" + "="*60)
passed = sum(1 for r in results if r[0] == "PASS")
failed = sum(1 for r in results if r[0] == "FAIL")
print(f"  RESULTS: {passed} passed, {failed} failed out of {len(results)} tests")

if failed == 0:
    print("  *** ALL TESTS PASSED — SmartMart AI is fully operational! ***")
else:
    print("  Some tests FAILED:")
    for r in results:
        if r[0] == "FAIL":
            print(f"    - {r[1]}")
            print(f"      {r[2]}")
print("="*60 + "\n")

# Cleanup debug index
import shutil
if os.path.exists("faiss_index_debug"):
    shutil.rmtree("faiss_index_debug")
    print("  (debug FAISS index cleaned up)")
