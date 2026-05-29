"""
query_router.py  –  SmartMart AI Hybrid Query Router
=====================================================

Routes incoming queries to one of three paths:

  "structured"    → pandas DataFrame filtering  (price / category / rating / stock)
  "semantic"      → RAG vector retrieval + Groq LLM
  "domain_reject" → polite refusal (iPhones, Bitcoin, etc.)

Why this exists
---------------
The RAG similarity-score filter is correct to reject truly off-topic queries,
but it also rejects VALID structured queries like "products under ₹500" because
those phrases don't appear verbatim in product text chunks.

The fix: intercept structured queries BEFORE the RAG pipeline and answer them
directly with pandas — 100% accurate, zero hallucination risk, zero LLM calls.
"""

from __future__ import annotations
import re
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Off-topic keywords  (domain guard)
# ═══════════════════════════════════════════════════════════════════════════

_OFF_TOPIC: list[str] = [
    "iphone", "android phone", "samsung phone", "oneplus", "pixel phone",
    "laptop", "macbook", "computer", "tablet", "ipad",
    "bitcoin", "crypto", "ethereum", "nft", "stock market", "nse", "bse", "mutual fund",
    "movie", "netflix", "amazon prime", "hotstar", "series", "web series",
    "spotify", "song", "music album",
    "flight", "airline", "hotel booking", "train ticket", "bus ticket",
    "visa", "passport", "immigration",
    "cricket score", "football score", "ipl score",
    "weather forecast", "politics", "election",
]


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Structured query signal patterns
# ═══════════════════════════════════════════════════════════════════════════

_STRUCTURED_SIGNALS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in [
        # price comparisons
        r"\b(under|below|less\s+than)\b.{0,15}\d+",
        r"\b(above|over|more\s+than)\b.{0,15}\d+",
        r"\bbetween\b.{0,10}\d+.{0,10}\d+",
        r"\d+.{0,10}\bto\b.{0,10}\d+",
        r"\b(cheapest|lowest\s+price|most\s+expensive|highest\s+price)\b",
        r"₹\s*\d+",
        r"\brs\.?\s*\d+",
        r"\d+\s*rupees?\b",
        # rating filters
        r"\brating\b.{0,25}\d",
        r"\brated\b.{0,20}(above|over|below|under)\b",
        r"\b(top\s+rated|best\s+rated|highest\s+rated)\b",
        # stock
        r"\bin\s+stock\b",
        r"\bout\s+of\s+stock\b",
        r"\bavailable\s+(products?|items?)\b",
        # list/show/all intent
        r"\b(show|list|display|give\s+me|find)\b.{0,20}(all\s+)?(products?|items?)",
        r"\ball\s+(products?|items?)\b",
    ]
]

# Every actual category from the CSV (lowercase for matching)
_CATEGORIES: list[str] = [
    "dairy", "beverages", "tea", "breakfast", "cereals",
    "chocolates", "candies", "cooking oil", "grains", "flour",
    "pulses", "lentils", "salt", "spices", "sauces", "condiments",
    "snacks", "biscuits", "instant foods", "dry fruits", "nuts",
    "health drinks", "supplements", "baby foods", "jams", "spreads",
    "natural foods", "dairy alternatives",
]

# Intent words that alone don't indicate structured query
_INTENT_WORDS = {
    "show", "list", "give", "what", "display", "find", "get",
    "all", "any", "are", "have", "products", "items", "available",
    "do", "you", "sell", "carry", "stock",
}


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Public classifier
# ═══════════════════════════════════════════════════════════════════════════

def classify_query(query: str) -> str:
    """
    Returns one of: "domain_reject" | "structured" | "semantic"
    """
    q = query.strip().lower()

    # ── domain guard ──────────────────────────────────────────────────────
    for kw in _OFF_TOPIC:
        if kw in q:
            return "domain_reject"

    # ── structured signal ─────────────────────────────────────────────────
    for pattern in _STRUCTURED_SIGNALS:
        if pattern.search(q):
            return "structured"

    # ── bare category mention (e.g. "dairy products", "show snacks") ──────
    tokens = set(re.findall(r"\w+", q)) - _INTENT_WORDS
    for cat in _CATEGORIES:
        cat_words = set(cat.split())
        if cat_words and cat_words <= tokens:
            return "structured"

    return "semantic"


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Pandas filter helpers
# ═══════════════════════════════════════════════════════════════════════════

def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "price"  in df.columns: df["price"]  = pd.to_numeric(df["price"],  errors="coerce")
    if "rating" in df.columns: df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    return df

def _nums(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]

def _cat_match(df: pd.DataFrame, keyword: str) -> pd.DataFrame:
    if "category" not in df.columns:
        return df
    return df[df["category"].str.lower().str.contains(keyword, na=False)].reset_index(drop=True)

def _find_category(q: str) -> str | None:
    for cat in _CATEGORIES:
        if cat in q:
            return cat
    return None


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Query parser → filter dispatcher
# ═══════════════════════════════════════════════════════════════════════════

def _apply_filter(q: str, df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Parse query tokens and apply the matching pandas filter(s)."""
    df   = _coerce(df)
    cat  = _find_category(q)
    nums = _nums(q)

    def with_cat(result: pd.DataFrame) -> pd.DataFrame:
        return _cat_match(result, cat) if cat else result

    # price range  (between X and Y  /  X to Y)
    if re.search(r"\bbetween\b", q) or re.search(r"\d+\s*to\s*\d+", q):
        if len(nums) >= 2:
            lo, hi = sorted(nums[:2])
            result = df[(df["price"] >= lo) & (df["price"] <= hi)].sort_values("price")
            return with_cat(result).reset_index(drop=True), f"🛒 Products between ₹{lo:.0f} and ₹{hi:.0f}:"

    # price under / below / less than
    if re.search(r"\b(under|below|less\s+than)\b", q) and nums:
        val    = nums[0]
        result = df[df["price"] <= val].sort_values("price")
        cat_lbl = f" in {cat.title()}" if cat else ""
        return with_cat(result).reset_index(drop=True), f"🛒 Products{cat_lbl} under ₹{val:.0f}:"

    # price above / over / more than
    if re.search(r"\b(above|over|more\s+than)\b", q) and nums:
        val    = nums[0]
        result = df[df["price"] >= val].sort_values("price", ascending=False)
        cat_lbl = f" in {cat.title()}" if cat else ""
        return with_cat(result).reset_index(drop=True), f"💰 Products{cat_lbl} above ₹{val:.0f}:"

    # cheapest
    if re.search(r"\b(cheapest|lowest\s+price)\b", q):
        base = _cat_match(df, cat) if cat else df
        return base.nsmallest(10, "price").reset_index(drop=True), "💸 Cheapest products:"

    # most expensive
    if re.search(r"\b(most\s+expensive|highest\s+price)\b", q):
        base = _cat_match(df, cat) if cat else df
        return base.nlargest(10, "price").reset_index(drop=True), "💎 Most expensive products:"

    # top / best rated
    if re.search(r"\b(top\s+rated|best\s+rated|highest\s+rated)\b", q):
        base = _cat_match(df, cat) if cat else df
        return base.nlargest(10, "rating").reset_index(drop=True), "🏆 Top rated products:"

    # rating above N
    if re.search(r"\brating\b.{0,25}(above|over|greater|more)", q) and nums:
        val    = nums[0]
        result = df[df["rating"] >= val].sort_values("rating", ascending=False)
        return with_cat(result).reset_index(drop=True), f"⭐ Products rated {val}+ stars:"

    # rating below N
    if re.search(r"\brating\b.{0,25}(below|under|less)", q) and nums:
        val    = nums[0]
        result = df[df["rating"] <= val].sort_values("rating")
        return with_cat(result).reset_index(drop=True), f"⭐ Products rated below {val} stars:"

    # in stock
    if re.search(r"\bin\s+stock\b|\bavailable\b", q):
        numeric = pd.to_numeric(df.get("stock", pd.Series(dtype=float)), errors="coerce")
        if numeric.notna().any():
            result = df[numeric > 0]
        else:
            result = df[df["stock"].astype(str).str.lower().str.contains("in stock", na=False)]
        return with_cat(result).reset_index(drop=True), "✅ Products currently in stock:"

    # out of stock
    if re.search(r"\bout\s+of\s+stock\b", q):
        numeric = pd.to_numeric(df.get("stock", pd.Series(dtype=float)), errors="coerce")
        if numeric.notna().any():
            result = df[numeric <= 0]
        else:
            result = df[df["stock"].astype(str).str.lower().str.contains("out", na=False)]
        return result.reset_index(drop=True), "❌ Products out of stock:"

    # bare category listing
    if cat:
        result = _cat_match(df, cat)
        return result, f"🏪 All products in {cat.title()}:"

    # fallback
    return df.head(15).reset_index(drop=True), "🛒 Products in our catalog:"


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Format results as readable chat text
# ═══════════════════════════════════════════════════════════════════════════

def _format_results(df: pd.DataFrame, heading: str, max_rows: int = 12) -> str:
    if df.empty:
        return "I couldn't find any products matching that filter in our SmartMart database."

    shown = df.head(max_rows)
    total = len(df)
    lines = [f"{heading}\n"]

    for _, row in shown.iterrows():
        name   = row.get("product_name", "Unknown")
        price  = row.get("price", None)
        rating = row.get("rating", None)
        offer  = str(row.get("offer", "")).strip()
        brand  = str(row.get("brand", "")).strip()

        p_str = f"₹{price:.0f}" if pd.notna(price) else "N/A"
        r_str = f"  ⭐ {rating}" if pd.notna(rating) else ""
        b_str = f"  ({brand})" if brand and brand.lower() != "nan" else ""
        o_str = (f"  🏷️ {offer}"
                 if offer and offer.lower() not in ("nan", "no current offer", "")
                 else "")

        lines.append(f"• **{name}**{b_str} — {p_str}{r_str}{o_str}")

    if total > max_rows:
        lines.append(f"\n_Showing {max_rows} of {total} matching products._")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# 7.  Public entry point  (same return shape as ask_grounded)
# ═══════════════════════════════════════════════════════════════════════════

def handle_structured_query(query: str, df: pd.DataFrame) -> dict:
    """
    Parse the query, filter the DataFrame, return a response dict.

    Return shape is identical to ask_grounded() so app.py needs
    zero special-casing for structured vs semantic results.
    """
    if df is None or df.empty:
        return _refuse("No dataset loaded. Please load the sample dataset first.")

    try:
        result_df, heading = _apply_filter(query.lower(), df)
    except Exception as exc:
        return _refuse(f"Filter error: {exc}")

    answer = _format_results(result_df, heading)

    return {
        "answer":        answer,
        "source_docs":   [],
        "scores":        [],
        "refused":       result_df.empty,
        "refusal_type":  "no_results" if result_df.empty else None,
        "route":         "structured",
        "filtered_df":   result_df,
    }


def _refuse(msg: str) -> dict:
    return {
        "answer":       msg,
        "source_docs":  [],
        "scores":       [],
        "refused":      True,
        "refusal_type": "no_results",
        "route":        "structured",
        "filtered_df":  pd.DataFrame(),
    }
