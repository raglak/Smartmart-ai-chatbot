# 🛒 SmartMart AI — Intelligent Supermarket RAG Chatbot

> A portfolio-grade AI-powered supermarket assistant built with LangChain, FAISS, HuggingFace Embeddings, and Groq LLM.

![SmartMart AI](https://img.shields.io/badge/SmartMart-AI-6c63ff?style=for-the-badge&logo=streamlit)
![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-llama3--8b-orange?style=for-the-badge)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **RAG Pipeline** | Semantic search over product catalog using FAISS |
| 💬 **Conversational AI** | Multi-turn chat with memory using `ConversationalRetrievalChain` |
| 📁 **Multi-format Upload** | Supports CSV, PDF, and TXT files |
| 🏷️ **Offer Highlights** | Automatically surfaces active deals and discounts |
| 🎯 **Smart Recommendations** | "People also buy" and query-based product suggestions |
| 📊 **Explore Dashboard** | Category breakdown, price ranges, top-rated products |
| 🔍 **Product Filtering** | Filter by category, price budget, and keyword search |
| 🌙 **Premium Dark UI** | Modern glassmorphism design with smooth animations |

---

## 🚀 Quick Start

### 1. Clone / Download

```bash
cd chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up API Key

Edit `.env` and add your [Groq API key](https://console.groq.com):

```env
GROQ_API_KEY=gsk_your_key_here
```

Or enter it directly in the sidebar when the app is running.

### 5. Run the App

```bash
streamlit run app.py
```

Visit **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
chatbot/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── .env                    # API key configuration
├── README.md               # This file
│
├── data/
│   └── supermarket_products.csv   # Sample dataset (90+ products)
│
└── utils/
    ├── __init__.py
    ├── data_loader.py      # CSV / PDF / TXT loading & document conversion
    ├── chunking.py         # RecursiveCharacterTextSplitter
    ├── embeddings.py       # HuggingFace all-MiniLM-L6-v2 (cached singleton)
    ├── vectorstore.py      # FAISS build, save, and load
    ├── retriever.py        # Similarity search wrapper
    ├── chatbot.py          # Groq LLM + ConversationalRetrievalChain
    └── recommendation.py   # Product recommendations, offers, filtering
```

---

## 💬 Example Queries

| Query | What it does |
|-------|-------------|
| `"Show products under ₹500"` | Price-filtered product recommendations |
| `"Suggest healthy breakfast items"` | Semantic search + LLM response |
| `"Which products have high protein?"` | Nutrition-aware retrieval |
| `"What are today's offers?"` | Offer highlighting |
| `"Compare olive oils"` | Side-by-side product comparison |
| `"Which snacks are best for kids?"` | Age-targeted recommendations |
| `"Do you have sugar-free products?"` | Dietary filter query |
| `"Recommend products for gym diet"` | Health & fitness recommendations |

---

## 📊 Sample Dataset

The bundled `data/supermarket_products.csv` contains **90+ products** across:

- 🥛 Dairy & Dairy Alternatives
- 🥣 Breakfast & Cereals
- 🍪 Snacks & Biscuits
- 🫒 Cooking Oils
- 🌿 Health Supplements
- 🫖 Beverages & Tea
- 🧂 Salt & Spices
- 🍫 Chocolates & Candies
- 🌾 Grains & Pulses
- 🍯 Jams & Spreads
- 🥜 Dry Fruits & Nuts

### CSV Column Schema

| Column | Type | Description |
|--------|------|-------------|
| `product_name` | string | Full product name |
| `category` | string | Product category |
| `brand` | string | Brand name |
| `price` | float | Price in ₹ |
| `stock` | int | Available quantity |
| `rating` | float | 1–5 star rating |
| `description` | string | Product description |
| `offer` | string | Active offer or "No Current Offer" |
| `nutrition_info` | string | Nutritional details |

---

## ⚙️ RAG Pipeline Details

```
1. Load Dataset (CSV/PDF/TXT)
       ↓
2. Convert to LangChain Documents
       ↓
3. RecursiveCharacterTextSplitter
   chunk_size=1000, overlap=200
       ↓
4. HuggingFace Embeddings
   (all-MiniLM-L6-v2, 384-dim)
       ↓
5. FAISS Vector Store
   (persisted locally)
       ↓
6. Similarity Search (top-5)
       ↓
7. Groq llama3-8b-8192 LLM
   + ConversationBufferWindowMemory
       ↓
8. Conversational Response
```

---

## 🔧 Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `chunk_size` | 1000 | Max chars per chunk |
| `chunk_overlap` | 200 | Overlap between chunks |
| `retrieval_k` | 5 | Documents retrieved per query |
| `memory_window` | 10 | Conversation turns to remember |
| `LLM model` | `llama3-8b-8192` | Groq model |
| `temperature` | 0.4 | LLM creativity (0=deterministic) |
| `max_tokens` | 1024 | Max response length |

---

## 🔑 Getting a Free Groq API Key

1. Visit [console.groq.com](https://console.groq.com)
2. Sign up for a free account
3. Navigate to **API Keys** → **Create API Key**
4. Copy and paste into `.env` or the sidebar

Groq offers a **generous free tier** — perfect for this project.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit 1.32+ |
| LLM | Groq (`llama3-8b-8192`) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector DB | FAISS (CPU) |
| RAG Framework | LangChain |
| Data Processing | Pandas |
| PDF Loading | PyPDFLoader |
| Environment | python-dotenv |

---

## 📝 Notes

- First run will download the embedding model (~90 MB) — this is cached for subsequent runs.
- The FAISS index is persisted to `faiss_index/` directory.
- To force a rebuild of the vector store, delete the `faiss_index/` folder.
- For large datasets (>10,000 rows), the initial build may take a few minutes.

---

## 📄 License

MIT — Free to use and modify for personal and commercial projects.

---

<p align="center">Built with ❤️ using Python, LangChain, and Groq</p>
