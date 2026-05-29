"""
app.py - SmartMart AI: Supermarket RAG Chatbot
================================================
A modern AI-powered supermarket assistant built with:
  • Streamlit  (UI)
  • LangChain  (RAG pipeline & memory)
  • FAISS      (vector search)
  • HuggingFace all-MiniLM-L6-v2 (embeddings)
  • Groq llama3-8b-8192 (LLM)

Run: streamlit run app.py
"""

import os
import time
import re
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from utils.data_loader import load_documents
from utils.chunking import chunk_documents
from utils.vectorstore import build_vectorstore, load_vectorstore
from utils.chatbot import build_chain, ask, ask_grounded
from utils.query_router import classify_query, handle_structured_query
from utils.recommendation import (
    get_product_recommendations,
    get_offers,
    filter_by_budget,
    filter_by_category,
    get_top_rated,
    get_people_also_buy,
)

# ── Load .env ──────────────────────────────────────────────────────────────
load_dotenv()

# ── Auto-load API key from Streamlit Cloud secrets ──────────────────────────
# On Streamlit Cloud the .env file doesn't exist, so we pull the key from
# st.secrets instead.  Locally the .env still works as before.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass  # No secrets.toml locally — .env is used instead

def load_default_dataset(api_key: str):
    """Auto-load the bundled sample dataset."""
    default_path = "data/supermarket_products.csv"
    if not Path(default_path).exists():
        return None, None, None
    df, docs = load_documents(default_path)
    chunks   = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks, persist_path="faiss_index")
    chain    = build_chain(vectorstore, api_key)
    return df, vectorstore, chain


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SmartMart AI — Your Intelligent Supermarket Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:   #0a0e1a;
    --bg-secondary: #111827;
    --bg-card:      #1a2236;
    --bg-card-2:    #1e2d45;
    --accent:       #6c63ff;
    --accent-light: #a89cff;
    --accent-glow:  rgba(108,99,255,0.25);
    --green:        #10b981;
    --amber:        #f59e0b;
    --red:          #ef4444;
    --text-primary: #f0f4ff;
    --text-muted:   #8892a4;
    --border:       rgba(108,99,255,0.18);
    --gradient:     linear-gradient(135deg, #6c63ff 0%, #a855f7 100%);
    --gradient-gold:linear-gradient(135deg, #f59e0b 0%, #ef4444 100%);
}

/* ── Base ── */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ═══ SIDEBAR ═══ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1220 0%, #111827 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ── Sidebar logo area ── */
.sidebar-logo {
    background: var(--gradient);
    border-radius: 16px;
    padding: 18px 20px;
    text-align: center;
    margin-bottom: 18px;
    box-shadow: 0 4px 24px var(--accent-glow);
}
.sidebar-logo h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.45rem !important;
    font-weight: 700 !important;
    color: #fff !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.sidebar-logo p {
    font-size: 0.75rem !important;
    color: rgba(255,255,255,0.75) !important;
    margin: 4px 0 0 0 !important;
}

/* ── Sidebar sections ── */
.sidebar-section {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
.sidebar-section h4 {
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    color: var(--accent-light) !important;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin: 0 0 10px 0 !important;
}

/* ── Stat pill ── */
.stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(108,99,255,0.12);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.8rem;
    color: var(--accent-light);
    margin: 3px 2px;
}

/* ═══ HEADER HERO ═══ */
.hero-header {
    background: linear-gradient(135deg, #0d1220 0%, #1a1040 50%, #0d2040 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(108,99,255,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-header::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(168,85,247,0.1) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.1rem !important;
    font-weight: 800 !important;
    background: var(--gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 6px 0 !important;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: var(--text-muted);
    margin: 0 !important;
}

/* ═══ CHAT INTERFACE ═══ */
.chat-container {
    max-height: 62vh;
    overflow-y: auto;
    padding: 8px 4px;
    scroll-behavior: smooth;
}
.chat-container::-webkit-scrollbar { width: 4px; }
.chat-container::-webkit-scrollbar-track { background: transparent; }
.chat-container::-webkit-scrollbar-thumb { background: var(--accent); border-radius: 2px; }

/* ── Message bubbles ── */
.msg-wrapper {
    display: flex;
    gap: 12px;
    margin-bottom: 18px;
    animation: fadeInUp 0.3s ease;
}
.msg-wrapper.user { flex-direction: row-reverse; }

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

.msg-avatar {
    width: 36px; height: 36px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}
.msg-avatar.bot  { background: var(--gradient); }
.msg-avatar.user { background: linear-gradient(135deg,#10b981,#059669); }

.msg-bubble {
    max-width: 78%;
    padding: 12px 16px;
    border-radius: 16px;
    font-size: 0.9rem;
    line-height: 1.6;
}
.msg-bubble.bot {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-top-left-radius: 4px;
    color: var(--text-primary);
}
.msg-bubble.user {
    background: var(--gradient);
    border-top-right-radius: 4px;
    color: #fff;
}
.msg-timestamp {
    font-size: 0.68rem;
    color: var(--text-muted);
    margin-top: 4px;
    display: block;
}

/* ── Welcome message ── */
.welcome-box {
    background: linear-gradient(135deg, rgba(108,99,255,0.08), rgba(168,85,247,0.08));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.welcome-box h3 {
    font-size: 1.05rem !important;
    color: var(--accent-light) !important;
    margin: 0 0 8px 0 !important;
}

/* ── Suggested questions ── */
.suggested-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    margin-top: 12px;
}
.suggestion-chip {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 0.8rem;
    color: var(--text-primary);
    cursor: pointer;
    transition: all 0.2s;
    display: flex;
    align-items: center;
    gap: 6px;
}
.suggestion-chip:hover {
    background: rgba(108,99,255,0.15);
    border-color: var(--accent);
    color: var(--accent-light);
}

/* ═══ PRODUCT CARDS ═══ */
.product-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px;
    transition: all 0.25s ease;
    height: 100%;
    position: relative;
    overflow: hidden;
}
.product-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--gradient);
    opacity: 0;
    transition: opacity 0.25s;
}
.product-card:hover {
    transform: translateY(-3px);
    border-color: rgba(108,99,255,0.45);
    box-shadow: 0 8px 32px rgba(108,99,255,0.12);
}
.product-card:hover::before { opacity: 1; }

.product-name {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 4px;
    line-height: 1.3;
}
.product-brand {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-bottom: 8px;
}
.product-category {
    display: inline-block;
    background: rgba(108,99,255,0.12);
    color: var(--accent-light);
    padding: 2px 8px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 500;
    margin-bottom: 8px;
}
.product-price {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--green);
}
.product-price span { font-size: 0.75rem; color: var(--text-muted); }
.product-rating { color: var(--amber); font-size: 0.8rem; margin-top: 4px; }
.product-stock  { font-size: 0.75rem; color: var(--text-muted); margin-top: 2px; }

/* ── Offer badge ── */
.offer-badge {
    position: absolute;
    top: 12px; right: 12px;
    background: var(--gradient-gold);
    color: #fff;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 20px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* ═══ SECTION TITLES ═══ */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 20px 0 12px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ═══ STATUS BADGES ═══ */
.status-ready {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.3);
    color: #34d399;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
}
.status-waiting {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(245,158,11,0.12);
    border: 1px solid rgba(245,158,11,0.3);
    color: #fbbf24;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
}

/* ── Pulse dot ── */
.pulse-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #34d399;
    animation: pulse 1.5s infinite;
    display: inline-block;
}
@keyframes pulse {
    0%,100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.5; transform: scale(0.8); }
}

/* ── Typing animation ── */
.typing-dots span {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--accent-light);
    display: inline-block;
    animation: bounce 1.4s infinite ease-in-out;
    margin: 0 2px;
}
.typing-dots span:nth-child(1) { animation-delay: 0s; }
.typing-dots span:nth-child(2) { animation-delay: 0.16s; }
.typing-dots span:nth-child(3) { animation-delay: 0.32s; }
@keyframes bounce {
    0%,80%,100% { transform: translateY(0); }
    40%          { transform: translateY(-8px); }
}

/* ── Input area ── */
.stTextInput input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    padding: 12px 16px !important;
    font-size: 0.9rem !important;
}
.stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-glow) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--gradient) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 10px 20px !important;
    transition: all 0.25s !important;
    box-shadow: 0 4px 14px var(--accent-glow) !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px var(--accent-glow) !important;
}

/* ── Streamlit widgets ── */
.stFileUploader {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
}
.stSelectbox > div > div,
.stSlider .stSlider {
    background: var(--bg-card) !important;
}
label, .stMarkdown { color: var(--text-primary) !important; }
.stAlert { border-radius: 10px !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 20px 0 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-secondary) !important;
    border-radius: 12px !important;
    padding: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-muted) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: var(--gradient) !important;
    color: #fff !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ═══════════════════════════════════════════════════════════════════════════

def init_session():
    defaults = {
        "chat_history": [],       # list of {role, content, time}
        "chain": None,            # ConversationalRetrievalChain
        "vectorstore": None,      # FAISS instance
        "df": None,               # raw DataFrame
        "dataset_loaded": False,
        "groq_api_key": os.environ.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", "")),
        "processing": False,
        "pending_query": "",      # for suggestion chips
        "total_products": 0,
        "total_categories": 0,
        "auto_load_done": False,  # track if auto-load already ran
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ── Auto-load sample dataset if API key is set and data not yet loaded ──────
if (
    st.session_state.groq_api_key
    and not st.session_state.dataset_loaded
    and not st.session_state.auto_load_done
):
    st.session_state.auto_load_done = True   # prevent repeated attempts
    try:
        with st.spinner("🚀 SmartMart AI is starting up… loading sample catalog"):
            df, vs, chain = load_default_dataset(st.session_state.groq_api_key)
        if chain:
            st.session_state.df             = df
            st.session_state.vectorstore    = vs
            st.session_state.chain          = chain
            st.session_state.dataset_loaded = True
            if df is not None:
                st.session_state.total_products   = len(df)
                st.session_state.total_categories = (
                    df["category"].nunique() if "category" in df.columns else 0
                )
            st.rerun()
    except Exception as e:
        st.warning(f"⚠️ Auto-load failed: {e}. Please use the sidebar to load manually.")


# ═══════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def stars(rating: float | str) -> str:
    """Return a star string for a rating value."""
    try:
        r = float(rating)
        full  = int(r)
        empty = 5 - full
        return "★" * full + "☆" * empty + f" {r}"
    except Exception:
        return "★★★★☆"


def format_offer(offer: str) -> str:
    """Return offer text with a badge or empty string."""
    if not offer or str(offer).lower() in ("no current offer", "nan", "none"):
        return ""
    return offer


def stock_color(stock: str) -> str:
    try:
        s = int(stock)
        if s == 0:   return "🔴 Out of Stock"
        if s < 20:   return f"🟡 Low Stock ({s})"
        return f"🟢 In Stock ({s})"
    except Exception:
        return "🟢 In Stock"


def render_product_card(product: dict):
    """Render a single product card using HTML."""
    offer_html = ""
    offer = format_offer(str(product.get("offer", "")))
    if offer:
        offer_html = f'<div class="offer-badge">🏷️ OFFER</div>'

    rating = stars(product.get("rating", 4.0))
    stock  = stock_color(str(product.get("stock", "")))
    price  = product.get("price", "N/A")
    cat    = product.get("category", "")
    name   = product.get("product_name", "Unknown")
    brand  = product.get("brand", "")

    desc_raw = product.get("description", "")
    # Clean up description (remove "Product: ... Description:" prefix if present)
    if "Description:" in desc_raw:
        desc_raw = desc_raw.split("Description:")[-1].strip()
    desc = desc_raw[:120] + "..." if len(desc_raw) > 120 else desc_raw

    rupee = "₹"
    offer_tag = ""
    if offer:
        offer_tag = '<div style="margin-top:8px;font-size:0.72rem;color:var(--accent-light);background:rgba(108,99,255,0.08);padding:4px 8px;border-radius:6px;">🏷️ ' + offer + '</div>'

    _html = f"""
    <div class="product-card">
        {offer_html}
        <div class="product-category">{cat}</div>
        <div class="product-name">{name}</div>
        <div class="product-brand">{brand}</div>
        <div class="product-price">{rupee}{price}</div>
        <div class="product-rating">{rating}</div>
        <div class="product-stock">{stock}</div>
        {offer_tag}
        <div style="margin-top:8px;font-size:0.75rem;color:var(--text-muted);line-height:1.5;">{desc}</div>
    </div>
    """
    st.html(_html)


def process_uploaded_file(uploaded_file, api_key: str):
    """Process an uploaded file through the full RAG pipeline."""
    # Save to temp file
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    with st.spinner("📂 Loading dataset…"):
        df, docs = load_documents(tmp_path)

    st.toast(f"✅ Loaded {len(docs)} product records", icon="📦")

    with st.spinner("✂️ Chunking documents…"):
        chunks = chunk_documents(docs)

    with st.spinner("🧠 Building embeddings (first run may take ~60s)…"):
        vectorstore = build_vectorstore(chunks, persist_path="faiss_index")

    with st.spinner("🤖 Initialising SmartMart AI…"):
        chain = build_chain(vectorstore, api_key)

    os.unlink(tmp_path)
    return df, vectorstore, chain


def _old_load_default_dataset(api_key: str):
    """Auto-load the bundled sample dataset."""
    default_path = "data/supermarket_products.csv"
    if not Path(default_path).exists():
        return None, None, None

    df, docs = load_documents(default_path)
    chunks   = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks, persist_path="faiss_index")
    chain    = build_chain(vectorstore, api_key)
    return df, vectorstore, chain


def render_chat_message(role: str, content: str, timestamp: str = ""):
    """Render a single chat bubble."""
    if role == "user":
        st.markdown(f"""
        <div class="msg-wrapper user">
            <div class="msg-avatar user">👤</div>
            <div>
                <div class="msg-bubble user">{content}</div>
                <span class="msg-timestamp" style="text-align:right;display:block;">{timestamp}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="msg-wrapper bot">
            <div class="msg-avatar bot">🛒</div>
            <div>
                <div class="msg-bubble bot">{content}</div>
                <span class="msg-timestamp">{timestamp}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # Logo
    st.markdown("""
    <div class="sidebar-logo">
        <h1>🛒 SmartMart AI</h1>
        <p>Your Intelligent Supermarket Assistant</p>
    </div>
    """, unsafe_allow_html=True)

    # ── API Key ──────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><h4>🔑 API Configuration</h4>', unsafe_allow_html=True)
    api_input = st.text_input(
        "Groq API Key",
        value=st.session_state.groq_api_key or os.environ.get("GROQ_API_KEY", ""),
        type="password",
        placeholder="Auto-loaded from secrets  ✓" if os.environ.get("GROQ_API_KEY") else "gsk_...",
        label_visibility="collapsed",
    )
    if api_input:
        st.session_state.groq_api_key = api_input

    if st.session_state.groq_api_key:
        st.markdown('<span class="status-ready"><span class="pulse-dot"></span> API Key Set</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-waiting">⚠️ API Key Required</span>', unsafe_allow_html=True)
        st.caption("Get your free key at [console.groq.com](https://console.groq.com)")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Dataset Upload ────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><h4>📁 Dataset</h4>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload CSV / PDF / TXT",
        type=["csv", "pdf", "txt"],
        label_visibility="collapsed",
    )

    col_load1, col_load2 = st.columns(2)
    with col_load1:
        if st.button("🚀 Load File", use_container_width=True, disabled=uploaded_file is None):
            if not st.session_state.groq_api_key:
                st.error("Please enter your Groq API key first.")
            else:
                with st.spinner("Processing…"):
                    df, vs, chain = process_uploaded_file(uploaded_file, st.session_state.groq_api_key)
                st.session_state.df            = df
                st.session_state.vectorstore   = vs
                st.session_state.chain         = chain
                st.session_state.dataset_loaded = True
                st.session_state.chat_history  = []
                if df is not None:
                    st.session_state.total_products   = len(df)
                    st.session_state.total_categories = df["category"].nunique() if "category" in df.columns else 0
                st.success("✅ Dataset ready!")
                st.rerun()

    with col_load2:
        if st.button("📦 Sample", use_container_width=True):
            if not st.session_state.groq_api_key:
                st.error("Please enter your Groq API key first.")
            else:
                with st.spinner("Loading sample data…"):
                    df, vs, chain = load_default_dataset(st.session_state.groq_api_key)
                if chain:
                    st.session_state.df            = df
                    st.session_state.vectorstore   = vs
                    st.session_state.chain         = chain
                    st.session_state.dataset_loaded = True
                    st.session_state.chat_history  = []
                    if df is not None:
                        st.session_state.total_products   = len(df)
                        st.session_state.total_categories = df["category"].nunique() if "category" in df.columns else 0
                    st.success("✅ Sample dataset loaded!")
                    st.rerun()
                else:
                    st.error("Sample dataset not found.")

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Dataset Stats ─────────────────────────────────────────────────
    if st.session_state.dataset_loaded:
        st.markdown('<div class="sidebar-section"><h4>📊 Dataset Stats</h4>', unsafe_allow_html=True)
        st.markdown(f"""
        <span class="stat-pill">📦 {st.session_state.total_products} Products</span>
        <span class="stat-pill">🗂️ {st.session_state.total_categories} Categories</span>
        """, unsafe_allow_html=True)

        if st.session_state.df is not None:
            df = st.session_state.df
            if "price" in df.columns:
                df["price"] = pd.to_numeric(df["price"], errors="coerce")
                st.markdown(f"""
                <span class="stat-pill">💰 Avg ₹{df['price'].mean():.0f}</span>
                <span class="stat-pill">⬇️ Min ₹{df['price'].min():.0f}</span>
                <span class="stat-pill">⬆️ Max ₹{df['price'].max():.0f}</span>
                """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Filters ───────────────────────────────────────────────────────
    if st.session_state.dataset_loaded and st.session_state.df is not None:
        st.markdown('<div class="sidebar-section"><h4>🔍 Quick Filters</h4>', unsafe_allow_html=True)
        df = st.session_state.df

        categories = ["All"] + sorted(df["category"].dropna().unique().tolist()) if "category" in df.columns else ["All"]
        selected_cat = st.selectbox("Category", categories, label_visibility="collapsed")

        max_p = int(df["price"].max()) if "price" in df.columns else 5000
        budget = st.slider("Max Price (₹)", 0, max_p, max_p, step=50)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        selected_cat = "All"
        budget = 99999

    # ── Clear chat ────────────────────────────────────────────────────
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            # Rebuild chain to reset memory
            if st.session_state.vectorstore and st.session_state.groq_api_key:
                st.session_state.chain = build_chain(
                    st.session_state.vectorstore, st.session_state.groq_api_key
                )
            st.rerun()

    # ── Footer ────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption("SmartMart AI v1.0 · Powered by Groq llama-3.1-8b-instant & FAISS")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════

# ── Hero header ──────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1 class="hero-title">🛒 SmartMart AI</h1>
    <p class="hero-subtitle">
        Your AI-powered supermarket assistant — discover products, compare prices,
        explore offers, and get personalized recommendations instantly.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────
tab_chat, tab_products, tab_offers, tab_explore = st.tabs(
    ["💬 Chat", "🛍️ Products", "🏷️ Offers & Deals", "📊 Explore"]
)

# ═══════════════════════════════════════════════════════════════════════════
#  TAB 1 — CHAT
# ═══════════════════════════════════════════════════════════════════════════

with tab_chat:
    if not st.session_state.dataset_loaded:
        # ── Onboarding message ──────────────────────────────────────────
        st.markdown("""
        <div class="welcome-box">
            <h3>👋 Welcome to SmartMart AI!</h3>
            <p style="color:var(--text-muted);font-size:0.88rem;margin:0;">
                To get started, please:<br>
                <strong>1.</strong> Enter your Groq API key in the sidebar<br>
                <strong>2.</strong> Click <strong>"📦 Sample"</strong> to load the built-in dataset, or upload your own CSV
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Feature highlights
        f1, f2, f3, f4 = st.columns(4)
        features = [
            ("🧠", "RAG Pipeline", "Semantic search over product catalog"),
            ("💬", "Conversational", "Multi-turn chat with memory"),
            ("🏷️", "Offer Alerts", "Highlights current deals and discounts"),
            ("🎯", "Smart Recs", "Personalized product recommendations"),
        ]
        for col, (icon, title, desc) in zip([f1, f2, f3, f4], features):
            with col:
                st.markdown(f"""
                <div style="background:var(--bg-card);border:1px solid var(--border);border-radius:14px;padding:16px;text-align:center;height:120px;">
                    <div style="font-size:1.8rem;">{icon}</div>
                    <div style="font-weight:600;font-size:0.85rem;margin:6px 0 4px;">{title}</div>
                    <div style="font-size:0.72rem;color:var(--text-muted);">{desc}</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        # ── Chat messages ───────────────────────────────────────────────
        chat_area = st.container()
        with chat_area:
            if not st.session_state.chat_history:
                st.markdown("""
                <div class="welcome-box">
                    <h3>🛒 SmartMart AI is ready!</h3>
                    <p style="color:var(--text-muted);font-size:0.85rem;margin:4px 0 0;">
                        Ask me anything about products, prices, offers, or nutrition.
                    </p>
                </div>
                """, unsafe_allow_html=True)

                # Suggested questions
                st.markdown('<div class="section-title">💡 Try asking</div>', unsafe_allow_html=True)
                suggestions = [
                    ("🥣", "Suggest healthy breakfast items"),
                    ("💪", "Recommend products for gym diet"),
                    ("🍬", "Do you have sugar-free products?"),
                    ("💰", "Show products under ₹500"),
                    ("🧒", "Which snacks are best for kids?"),
                    ("🫒", "Compare olive oils"),
                    ("🏷️", "What are today's offers?"),
                    ("💊", "Which products have high protein?"),
                ]

                cols = st.columns(2)
                for i, (emoji, suggestion) in enumerate(suggestions):
                    with cols[i % 2]:
                        if st.button(f"{emoji} {suggestion}", key=f"sug_{i}", use_container_width=True):
                            st.session_state.pending_query = suggestion
                            st.rerun()
            else:
                for msg in st.session_state.chat_history:
                    render_chat_message(msg["role"], msg["content"], msg.get("time", ""))

        st.markdown("---")

        # ── Input row ───────────────────────────────────────────────────
        input_col, btn_col = st.columns([6, 1])
        with input_col:
            user_input = st.text_input(
                "Ask SmartMart AI…",
                value=st.session_state.pending_query,
                placeholder="e.g. 'Show healthy snacks under ₹100' or 'Compare peanut butters'",
                key="chat_input",
                label_visibility="collapsed",
            )
        with btn_col:
            send_btn = st.button("Send ➤", use_container_width=True)

        # ── Handle pending query from suggestion chips ───────────────────
        if st.session_state.pending_query:
            user_input = st.session_state.pending_query
            st.session_state.pending_query = ""
            send_btn = True

        # ── Process query ───────────────────────────────────────────────
        if send_btn and user_input.strip():
            query = user_input.strip()
            ts    = time.strftime("%H:%M")

            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user", "content": query, "time": ts
            })

            # ── Hybrid query routing ─────────────────────────────────────
            with st.spinner("🤖 SmartMart AI is thinking…"):
                route = classify_query(query)

                if route == "domain_reject":
                    result = {
                        "answer":       (
                            "I'm SmartMart AI 🛒 — your supermarket assistant! "
                            "I can only help with questions about our product catalog "
                            "(prices, offers, availability, nutrition, recommendations). "
                            "I'm not able to help with that topic. "
                            "Is there something from our store I can help you with?"
                        ),
                        "source_docs":  [],
                        "scores":       [],
                        "refused":      True,
                        "refusal_type": "domain",
                        "route":        "domain_reject",
                    }

                elif route == "structured":
                    # Direct pandas filtering — no LLM needed
                    result = handle_structured_query(query, st.session_state.df)

                else:
                    # Semantic RAG path — vector retrieval + Groq LLM
                    result = ask_grounded(
                        chain           = st.session_state.chain,
                        vectorstore     = st.session_state.vectorstore,
                        question        = query,
                        score_threshold = 1.5,
                        k               = 5,
                    )
                    result["route"] = "semantic"

            answer       = result["answer"]
            source_docs  = result.get("source_docs", [])
            scores       = result.get("scores", [])
            refused      = result["refused"]
            refusal_type = result["refusal_type"]
            route        = result.get("route", "semantic")

            ts = time.strftime("%H:%M")
            st.session_state.chat_history.append({
                "role": "bot", "content": answer, "time": ts
            })

            # ── Route badge ───────────────────────────────────────────────
            badge_map = {
                "structured":    ("🗂️ Answered by database filter", "#1e3a5f"),
                "semantic":      ("🧠 Answered by RAG retrieval",   "#2d1b4e"),
                "domain_reject": ("🚫 Outside supermarket scope",   "#3b1a1a"),
            }
            badge_text, badge_color = badge_map.get(route, ("", "#1a1a2e"))
            if badge_text:
                st.markdown(
                    f"<div style='font-size:0.72rem;color:#aaa;"
                    f"background:{badge_color};padding:3px 10px;"
                    f"border-radius:6px;display:inline-block;"
                    f"margin-bottom:6px;'>{badge_text}</div>",
                    unsafe_allow_html=True,
                )

            # ── Retrieved context panel (semantic path only) ──────────────
            if route == "semantic" and not refused and source_docs:
                with st.expander("🔍 Retrieved Context  |  Sources used to answer", expanded=False):
                    st.caption(
                        f"**{len(source_docs)} chunk(s)** passed the similarity filter. "
                        f"Lower score = more relevant."
                    )
                    for i, (doc, score) in enumerate(zip(source_docs, scores), 1):
                        meta    = doc.metadata or {}
                        product = meta.get("product_name", meta.get("source", f"Chunk {i}"))
                        bar_pct = max(0, int((1.5 - score) / 1.5 * 100))
                        st.markdown(
                            f"**{i}. {product}** &nbsp;&nbsp;"
                            f"<span style='color:#a78bfa;font-size:0.8rem;'>"
                            f"relevance {bar_pct}%  (score {score})</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""))
                        if i < len(source_docs):
                            st.divider()

            # ── Product recommendations (semantic path, not refused) ───────
            if route == "semantic" and not refused and source_docs and st.session_state.vectorstore:
                recs = get_product_recommendations(
                    st.session_state.vectorstore, query, k=4
                )
                if recs:
                    st.markdown('<div class="section-title">🎯 Related Products</div>', unsafe_allow_html=True)
                    cols = st.columns(min(len(recs), 4))
                    for col, product in zip(cols, recs):
                        with col:
                            render_product_card(product)

            st.rerun()
# ═══════════════════════════════════════════════════════════════════════════
#  TAB 2 — PRODUCTS
# ═══════════════════════════════════════════════════════════════════════════

with tab_products:
    if not st.session_state.dataset_loaded or st.session_state.df is None:
        st.info("👈 Load a dataset from the sidebar to view products.")
    else:
        df = st.session_state.df.copy()
        if "price" in df.columns:
            df["price"] = pd.to_numeric(df["price"], errors="coerce")

        # Apply sidebar filters
        if selected_cat != "All" and "category" in df.columns:
            df = df[df["category"] == selected_cat]
        if "price" in df.columns:
            df = df[df["price"] <= budget]

        st.markdown(
            f'<div class="section-title">🛍️ Products <span style="color:var(--text-muted);font-size:0.8rem;font-weight:400;">({len(df)} items)</span></div>',
            unsafe_allow_html=True,
        )

        # ── Search bar ────────────────────────────────────────────────
        search = st.text_input("🔍 Search products…", placeholder="Type a product name or keyword", label_visibility="collapsed")
        if search:
            mask = df.apply(lambda r: search.lower() in str(r).lower(), axis=1)
            df   = df[mask]

        if df.empty:
            st.warning("No products match your filters.")
        else:
            # Render product grid (4 per row)
            rows = [df.iloc[i:i+4] for i in range(0, len(df), 4)]
            for batch in rows:
                cols = st.columns(4)
                for col, (_, row) in zip(cols, batch.iterrows()):
                    with col:
                        product_dict = {
                            "product_name": row.get("product_name", ""),
                            "category":     row.get("category", ""),
                            "brand":        row.get("brand", ""),
                            "price":        row.get("price", ""),
                            "stock":        row.get("stock", ""),
                            "rating":       row.get("rating", ""),
                            "offer":        row.get("offer", ""),
                            "description":  row.get("description", ""),
                        }
                        render_product_card(product_dict)
                st.markdown("")  # spacing


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 3 — OFFERS & DEALS
# ═══════════════════════════════════════════════════════════════════════════

with tab_offers:
    if not st.session_state.dataset_loaded or st.session_state.df is None:
        st.info("👈 Load a dataset from the sidebar to view offers.")
    else:
        offer_df = get_offers(st.session_state.df)

        st.markdown(
            f'<div class="section-title">🏷️ Active Offers & Deals <span style="color:var(--text-muted);font-size:0.8rem;font-weight:400;">({len(offer_df)} deals)</span></div>',
            unsafe_allow_html=True,
        )

        if offer_df.empty:
            st.info("No active offers found in the current dataset.")
        else:
            rows = [offer_df.iloc[i:i+3] for i in range(0, len(offer_df), 3)]
            for batch in rows:
                cols = st.columns(3)
                for col, (_, row) in zip(cols, batch.iterrows()):
                    with col:
                        product_dict = {
                            "product_name": row.get("product_name", ""),
                            "category":     row.get("category", ""),
                            "brand":        row.get("brand", ""),
                            "price":        row.get("price", ""),
                            "stock":        row.get("stock", ""),
                            "rating":       row.get("rating", ""),
                            "offer":        row.get("offer", ""),
                            "description":  row.get("description", ""),
                        }
                        # Highlight offer text
                        st.markdown(f"""
                        <div style="background:linear-gradient(135deg,rgba(245,158,11,0.1),rgba(239,68,68,0.08));
                             border:1px solid rgba(245,158,11,0.25);border-radius:10px;
                             padding:8px 12px;margin-bottom:8px;font-size:0.8rem;font-weight:600;
                             color:#fbbf24;">
                            🏷️ {row.get('offer', '')}
                        </div>
                        """, unsafe_allow_html=True)
                        render_product_card(product_dict)
                st.markdown("")


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 4 — EXPLORE
# ═══════════════════════════════════════════════════════════════════════════

with tab_explore:
    if not st.session_state.dataset_loaded or st.session_state.df is None:
        st.info("👈 Load a dataset from the sidebar to explore.")
    else:
        df = st.session_state.df.copy()

        exp_col1, exp_col2 = st.columns([1, 1])

        # ── Category breakdown ────────────────────────────────────────
        with exp_col1:
            st.markdown('<div class="section-title">🗂️ Category Breakdown</div>', unsafe_allow_html=True)
            if "category" in df.columns:
                cat_counts = df["category"].value_counts().reset_index()
                cat_counts.columns = ["Category", "Products"]
                st.dataframe(
                    cat_counts,
                    use_container_width=True,
                    hide_index=True,
                )

        # ── Price distribution ────────────────────────────────────────
        with exp_col2:
            st.markdown('<div class="section-title">💰 Price Ranges</div>', unsafe_allow_html=True)
            if "price" in df.columns:
                df["price"] = pd.to_numeric(df["price"], errors="coerce")
                bins   = [0, 50, 100, 200, 500, 1000, float("inf")]
                labels = ["₹0–50", "₹51–100", "₹101–200", "₹201–500", "₹501–1000", "₹1000+"]
                df["price_range"] = pd.cut(df["price"], bins=bins, labels=labels)
                price_counts = df["price_range"].value_counts().sort_index().reset_index()
                price_counts.columns = ["Price Range", "Products"]
                st.dataframe(price_counts, use_container_width=True, hide_index=True)

        # ── Top rated products ────────────────────────────────────────
        st.markdown('<div class="section-title">⭐ Top Rated Products</div>', unsafe_allow_html=True)
        top = get_top_rated(df, n=8)
        if not top.empty:
            cols = st.columns(4)
            for i, (_, row) in enumerate(top.iterrows()):
                with cols[i % 4]:
                    product_dict = {
                        "product_name": row.get("product_name", ""),
                        "category":     row.get("category", ""),
                        "brand":        row.get("brand", ""),
                        "price":        row.get("price", ""),
                        "stock":        row.get("stock", ""),
                        "rating":       row.get("rating", ""),
                        "offer":        row.get("offer", ""),
                        "description":  row.get("description", ""),
                    }
                    render_product_card(product_dict)

        # ── Budget explorer ───────────────────────────────────────────
        st.markdown('<div class="section-title">🎯 Budget Explorer</div>', unsafe_allow_html=True)
        b_col1, b_col2 = st.columns([2, 1])
        with b_col1:
            explore_budget = st.slider("Set Your Budget (₹)", 0, 2500, 500, step=50, key="explore_budget")
        with b_col2:
            explore_cat    = st.selectbox(
                "Category",
                ["All"] + sorted(df["category"].dropna().unique().tolist()) if "category" in df.columns else ["All"],
                key="explore_cat",
            )

        budget_df = filter_by_budget(df, explore_budget)
        if explore_cat != "All":
            budget_df = filter_by_category(budget_df, explore_cat)

        if not budget_df.empty:
            st.caption(f"Found {len(budget_df)} products within ₹{explore_budget}" + (f" in '{explore_cat}'" if explore_cat != "All" else ""))
            show_n  = min(8, len(budget_df))
            cols    = st.columns(4)
            for i, (_, row) in enumerate(budget_df.head(show_n).iterrows()):
                with cols[i % 4]:
                    render_product_card({
                        "product_name": row.get("product_name", ""),
                        "category":     row.get("category", ""),
                        "brand":        row.get("brand", ""),
                        "price":        row.get("price", ""),
                        "stock":        row.get("stock", ""),
                        "rating":       row.get("rating", ""),
                        "offer":        row.get("offer", ""),
                        "description":  row.get("description", ""),
                    })
        else:
            st.warning(f"No products found under ₹{explore_budget}" + (f" in '{explore_cat}'" if explore_cat != "All" else "") + ".")

        # ── Full dataset view ─────────────────────────────────────────
        with st.expander("📋 View Full Dataset"):
            st.dataframe(df, use_container_width=True, hide_index=True)
