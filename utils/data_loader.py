"""
data_loader.py - Handles loading of CSV, PDF, and TXT files.
Converts each row / chunk into a LangChain Document.
"""

import pandas as pd
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_csv(file_path: str) -> tuple[pd.DataFrame, list[Document]]:
    """
    Load a CSV file and convert each row into a LangChain Document.

    Returns
    -------
    df : pd.DataFrame  – raw data for display
    docs : list[Document] – one document per product row
    """
    df = pd.read_csv(file_path)

    # Normalise column names (strip whitespace, lowercase)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    docs: list[Document] = []
    for _, row in df.iterrows():
        text = _row_to_text(row)
        metadata = {
            "product_name": str(row.get("product_name", "Unknown")),
            "category": str(row.get("category", "Unknown")),
            "brand": str(row.get("brand", "Unknown")),
            "price": str(row.get("price", "N/A")),
            "stock": str(row.get("stock", "N/A")),
            "rating": str(row.get("rating", "N/A")),
            "offer": str(row.get("offer", "No Current Offer")),
            "source": "csv",
        }
        docs.append(Document(page_content=text, metadata=metadata))

    return df, docs


def _row_to_text(row: pd.Series) -> str:
    """Turn a single DataFrame row into a rich descriptive text."""
    parts = []

    if pd.notna(row.get("product_name")):
        parts.append(f"Product: {row['product_name']}")
    if pd.notna(row.get("brand")):
        parts.append(f"Brand: {row['brand']}")
    if pd.notna(row.get("category")):
        parts.append(f"Category: {row['category']}")
    if pd.notna(row.get("price")):
        parts.append(f"Price: ₹{row['price']}")
    if pd.notna(row.get("stock")):
        parts.append(f"Stock Available: {row['stock']} units")
    if pd.notna(row.get("rating")):
        parts.append(f"Rating: {row['rating']}/5")
    if pd.notna(row.get("description")):
        parts.append(f"Description: {row['description']}")
    if pd.notna(row.get("offer")):
        parts.append(f"Current Offer: {row['offer']}")
    if pd.notna(row.get("nutrition_info")):
        parts.append(f"Nutrition Information: {row['nutrition_info']}")

    return ". ".join(parts)


# ---------------------------------------------------------------------------
# PDF loading
# ---------------------------------------------------------------------------

def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF and return its pages as LangChain Documents."""
    loader = PyPDFLoader(file_path)
    return loader.load()


# ---------------------------------------------------------------------------
# TXT loading
# ---------------------------------------------------------------------------

def load_txt(file_path: str) -> list[Document]:
    """Load a plain-text file as a LangChain Document."""
    loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def load_documents(file_path: str) -> tuple[pd.DataFrame | None, list[Document]]:
    """
    Auto-detect file type and load documents.

    Returns (df, docs) – df is None for non-CSV files.
    """
    ext = Path(file_path).suffix.lower()

    if ext == ".csv":
        return load_csv(file_path)
    elif ext == ".pdf":
        return None, load_pdf(file_path)
    elif ext == ".txt":
        return None, load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
