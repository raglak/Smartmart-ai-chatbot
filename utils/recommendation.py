"""
recommendation.py - Product recommendation engine.
Finds related products, offers, and "People also buy" suggestions.
"""

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from utils.retriever import retrieve_with_scores


# ---------------------------------------------------------------------------
# Core recommendation helpers
# ---------------------------------------------------------------------------

def get_product_recommendations(
    vectorstore: FAISS,
    query: str,
    k: int = 6,
    score_threshold: float = 1.2,
) -> list[dict]:
    """
    Retrieve the top-k most relevant products for a given query.

    Returns a list of product dicts with metadata and similarity score.
    """
    results = retrieve_with_scores(vectorstore, query, k=k)

    recommendations = []
    seen = set()

    for doc, score in results:
        name = doc.metadata.get("product_name", "Unknown")

        # Deduplicate by product name
        if name in seen:
            continue
        seen.add(name)

        # Only include reasonably relevant results
        if score < score_threshold:
            recommendations.append({
                "product_name": name,
                "category": doc.metadata.get("category", "N/A"),
                "brand": doc.metadata.get("brand", "N/A"),
                "price": doc.metadata.get("price", "N/A"),
                "stock": doc.metadata.get("stock", "N/A"),
                "rating": doc.metadata.get("rating", "N/A"),
                "offer": doc.metadata.get("offer", "No Current Offer"),
                "description": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "relevance_score": round(score, 4),
            })

    return recommendations


def get_offers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter and return only products that currently have offers.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    col = "offer" if "offer" in df.columns else None
    if col is None:
        return pd.DataFrame()

    offer_mask = (
        df[col].notna()
        & ~df[col].str.lower().str.contains("no current offer", na=True)
    )
    return df[offer_mask].reset_index(drop=True)


def filter_by_budget(df: pd.DataFrame, max_price: float) -> pd.DataFrame:
    """Return products at or below the given price."""
    if df is None or df.empty or "price" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df[df["price"] <= max_price].sort_values("price").reset_index(drop=True)


def filter_by_category(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Return products in the given category (case-insensitive)."""
    if df is None or df.empty or "category" not in df.columns:
        return pd.DataFrame()

    mask = df["category"].str.lower().str.contains(category.lower(), na=False)
    return df[mask].reset_index(drop=True)


def get_top_rated(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return the top-n rated products."""
    if df is None or df.empty or "rating" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    return df.nlargest(n, "rating").reset_index(drop=True)


def get_people_also_buy(
    vectorstore: FAISS,
    product_name: str,
    k: int = 4,
) -> list[dict]:
    """
    Find products often bought together with the given product.
    Uses the product name as a semantic query.
    """
    query = f"products similar to or complementary with {product_name}"
    results = get_product_recommendations(vectorstore, query, k=k + 1)

    # Exclude the product itself
    filtered = [r for r in results if r["product_name"].lower() != product_name.lower()]
    return filtered[:k]
