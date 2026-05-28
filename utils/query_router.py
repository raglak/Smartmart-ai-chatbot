"""
query_router.py  –  SmartMart AI Hybrid Query Router
=====================================================
Classifies an incoming user query as either:
  • "structured"  →  answer with pandas filtering on the CSV
  • "semantic"    →  answer with the RAG pipeline

Then, for structured queries, executes the appropriate filter and formats
a clean, human-readable response.

Design goals
------------
* Beginner-friendly: every function has a single responsibility.
* Production-style: regex patterns are compiled once, exceptions are caught.
* Zero architecture changes: the router is just a helper called from chatbot.py.
"""

import re
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# Category aliases  (maps common user words → actual CSV category values)
# ---------------------------------------------------------------------------

CATEGORY_ALIASES: dict[str, str] = {
    # Dairy
    "dairy":            "Dairy",
    "milk":             "Dairy",
    "cheese":           "Dairy",
    "butter":           "Dairy",
    "curd":             "Dairy",
    "paneer":           "Dairy",
    "yogurt":           "Dairy",
    "dairy alternatives": "Dairy Alternatives",
    "oat milk":         "Dairy Alternatives",
    "soy milk":         "Dairy Alternatives",
    # Snacks
    "snacks":           "Snacks & Biscuits",
    "biscuits":         "Snacks & Biscuits",
    "cookies":          "Snacks & Biscuits",
    "chips":            "Snacks & Biscuits",
    "namkeen":          "Snacks & Biscuits",
    # Beverages
    "beverages":        "Beverages & Tea",
    "drinks":           "Beverages & Tea",
    "tea":              "Beverages & Tea",
    "coffee":           "Beverages & Tea",
    "juice":            "Beverages & Tea",
    # Grains
    "grains":           "Grains & Flour",
    "flour":            "Grains & Flour",
    "atta":             "Grains & Flour",
    "rice":             "Grains & Flour",
    "wheat":            "Grains & Flour",
    # Cooking oil
    "oil":              "Cooking Oil",
    "cooking oil":      "Cooking Oil",
    "sunflower oil":    "Cooking Oil",
    # Breakfast
    "breakfast":        "Breakfast & Cereals",
    "cereals":          "Breakfast & Cereals",
    "oats":             "Breakfast & Cereals",
    "cornflakes":       "Breakfast & Cereals",
    # Chocolates
    "chocolates":       "Chocolates & Candies",
    "candy":            "Chocolates & Candies",
    "candies":          "Chocolates & Candies",
    "sweets":           "Chocolates & Candies",
    # Health
    "health drinks":    "Health Drinks",
    "health supplements": "Health Supplements",
    "supplements":      "Health Supplements",
    "protein":          "Health Supplements",
    "vitamins":         "Health Supplements",
    # Others
    "pulses":           "Pulses & Lentils",
    "lentils":          "Pulses & Lentils",
    "dal":              "Pulses & Lentils",
    "spices":           "Salt & Spices",
    "salt":             "Salt & Spices",
    "masala":           "Salt & Spices",
    "sauces":           "Sauces & Condiments",
    "ketchup":          "Sauces & Condiments",
    "jam":              "Jams & Spreads",
    "spreads":          "Jams & Spreads",
    "peanut butter":    "Jams & Spreads",
    "dry fruits":       "Dry Fruits & Nuts",
    "nuts":             "Dry Fruits & Nuts",
    "almonds":          "Dry Fruits & Nuts",
    "cashews":          "Dry Fruits & Nuts",
    "instant":          "Instant Foods",
    "noodles":          "Instant Foods",
    "maggi":            "Instant Foods",
    "natural":          "Natural Foods",
    "organic":          "Natural Foods",
    "baby food":        "Baby Foods",
    "baby":             "Baby Foods",
}

# ---------------------------------------------------------------------------
# Compiled regex patterns for structured-query detection
# ---------------------------------------------------------------------------

# Price patterns  e.g. "under ₹500", "below 200", "above ₹100", "less than 300"
_PRICE_PATTERN = re.compile(
    r"""
    (?:
        (?P<below_kw>under|below|less\s+than|cheaper\s+than|within|upto|up\s+to)
        \s*[₹rs\.]*\s*(?P<below_val>\d+(?:\.\d+)?)
    |
        (?P<above_kw>above|over|more\s+than|greater\s+than|exceeds?|atleast|at\s+least)
        \s*[₹rs\.]*\s*(?P<above_val>\d+(?:\.\d+)?)
    |
        (?:between\s+)?[₹rs\.]*\s*(?P<range_low>\d+(?:\.\d+)?)\s*(?:[-–]|to|and)\s*[₹rs\.]*\s*(?P<range_high>\d+(?:\.\d+)?)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Rating patterns  e.g. "rating above 4", "rated 4.5+", "stars above 4"
_RATING_PATTERN = re.compile(
    r"""
    (?:rating|rated|stars?)\s*
    (?:above|over|more\s+than|greater\s+than|atleast|at\s+least|of)?\s*
    (?P<rating>\d(?:\.\d)?)
    |
    (?P<rating2>\d(?:\.\d)?)\s*(?:\+|stars?|rating)
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Stock patterns  e.g. "in stock", "available", "out of stock"
_STOCK_PATTERN = re.compile(
    r"\b(?:in\s+stock|available|out\s+of\s+stock|not\s+available)\b",
    re.IGNORECASE,
)

# Category filter signals  e.g. "show dairy", "list snacks", "dairy items", "snack products"
_CATEGORY_TRIGGER = re.compile(
    r"\b(?:show|list|display|get|find|give|fetch|what\s+are|tell\s+me|filter)?\s*"
    r"(?:" + "|".join(re.escape(k) for k in CATEGORY_ALIASES) + r")"
    r"\s*(?:items?|products?|things?|stuff|options?)?\b",
    re.IGNORECASE,
)

# Strong structured-query trigger words
_STRUCTURED_TRIGGERS = re.compile(
    r"\b(?:show|list|display|filter|find|get|fetch|all|products?)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public API  –  classify_query
# ---------------------------------------------------------------------------

def classify_query(query: str) -> str:
    """
    Classify a user query as 'structured' or 'semantic'.

    Structured queries rely on explicit filter conditions (price, category,
    rating, stock) that are best served by pandas.  Semantic queries are
    open-ended and benefit from vector-similarity search + LLM reasoning.

    Parameters
    ----------
    query : str  –  raw user input

    Returns
    -------
    'structured' | 'semantic'
    """
    q = query.strip().lower()

    has_price    = bool(_PRICE_PATTERN.search(q))
    has_rating   = bool(_RATING_PATTERN.search(q))
    has_stock    = bool(_STOCK_PATTERN.search(q))
    has_category = bool(_CATEGORY_TRIGGER.search(q))

    if has_price or has_rating or has_stock or has_category:
        return "structured"

    return "semantic"


# ---------------------------------------------------------------------------
# Filter helpers  –  each handles one filter dimension
# ---------------------------------------------------------------------------

def _parse_price_condition(query: str) -> Optional[dict]:
    """
    Extract price filter parameters from a query string.

    Returns a dict like:
        {"type": "below", "value": 500}
        {"type": "above", "value": 200}
        {"type": "range", "low": 100, "high": 300}
    or None if no price condition found.
    """
    m = _PRICE_PATTERN.search(query)
    if not m:
        return None

    if m.group("below_val"):
        return {"type": "below", "value": float(m.group("below_val"))}
    if m.group("above_val"):
        return {"type": "above", "value": float(m.group("above_val"))}
    if m.group("range_low") and m.group("range_high"):
        return {
            "type": "range",
            "low":  float(m.group("range_low")),
            "high": float(m.group("range_high")),
        }
    return None


def _parse_rating_condition(query: str) -> Optional[float]:
    """
    Extract minimum rating threshold from a query.
    Returns a float (e.g. 4.0) or None.
    """
    m = _RATING_PATTERN.search(query)
    if not m:
        return None
    val = m.group("rating") or m.group("rating2")
    if val:
        return float(val)
    return None


def _parse_category(query: str) -> Optional[str]:
    """
    Detect category name from query via CATEGORY_ALIASES lookup.
    Returns the canonical CSV category string or None.
    """
    q_lower = query.lower()
    # Sort by length descending so longer, more specific phrases match first
    for alias in sorted(CATEGORY_ALIASES.keys(), key=len, reverse=True):
        if alias in q_lower:
            return CATEGORY_ALIASES[alias]
    return None


def _parse_stock_condition(query: str) -> Optional[str]:
    """
    Detect stock filter intent.
    Returns 'in_stock' | 'out_of_stock' | None.
    """
    q_lower = query.lower()
    if re.search(r"\b(?:out\s+of\s+stock|not\s+available)\b", q_lower):
        return "out_of_stock"
    if re.search(r"\b(?:in\s+stock|available)\b", q_lower):
        return "in_stock"
    return None


# ---------------------------------------------------------------------------
# Core filter function
# ---------------------------------------------------------------------------

def filter_products(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """
    Apply pandas filters to the product DataFrame based on the query.

    Handles combinations of:
      • Price  (below / above / range)
      • Category
      • Rating
      • Stock availability

    Parameters
    ----------
    df    : pd.DataFrame  –  the supermarket product catalog
    query : str           –  raw user query

    Returns
    -------
    pd.DataFrame  –  filtered rows (may be empty)
    """
    result = df.copy()

    # ── Price filter ──────────────────────────────────────────────────
    price_cond = _parse_price_condition(query)
    if price_cond:
        if price_cond["type"] == "below":
            result = result[result["price"] <= price_cond["value"]]
        elif price_cond["type"] == "above":
            result = result[result["price"] >= price_cond["value"]]
        elif price_cond["type"] == "range":
            result = result[
                (result["price"] >= price_cond["low"]) &
                (result["price"] <= price_cond["high"])
            ]

    # ── Category filter ───────────────────────────────────────────────
    category = _parse_category(query)
    if category:
        result = result[
            result["category"].str.lower() == category.lower()
        ]

    # ── Rating filter ─────────────────────────────────────────────────
    min_rating = _parse_rating_condition(query)
    if min_rating:
        result = result[result["rating"] >= min_rating]

    # ── Stock filter ──────────────────────────────────────────────────
    stock_cond = _parse_stock_condition(query)
    if stock_cond == "in_stock":
        result = result[result["stock"] > 0]
    elif stock_cond == "out_of_stock":
        result = result[result["stock"] == 0]

    return result


# ---------------------------------------------------------------------------
# Response formatter
# ---------------------------------------------------------------------------

def format_structured_response(df_filtered: pd.DataFrame, query: str) -> str:
    """
    Turn a filtered DataFrame into a clean, human-readable response string.

    Parameters
    ----------
    df_filtered : pd.DataFrame  –  rows that matched the filter
    query       : str           –  original query (used for context label)

    Returns
    -------
    str  –  formatted markdown-style response
    """
    if df_filtered.empty:
        return (
            "🔍 No products matched your filter criteria.\n\n"
            "Try broadening your search — for example, increasing the price "
            "limit or removing a category restriction. "
            "You can also ask me something like *'Show all snacks'* or "
            "*'Products under ₹200'*."
        )

    count = len(df_filtered)
    # Cap display at 10 to keep response readable
    display_df = df_filtered.head(10).sort_values("rating", ascending=False)

    lines: list[str] = [
        f"🛒 **Found {count} product{'s' if count > 1 else ''} matching your criteria:**\n"
    ]

    for _, row in display_df.iterrows():
        offer_badge = (
            f"  🏷️ *{row['offer']}*" if row.get("offer") and row["offer"] != "No Current Offer"
            else ""
        )
        stock_badge = "✅ In Stock" if row.get("stock", 0) > 0 else "❌ Out of Stock"
        rating_stars = "⭐" * int(round(float(row.get("rating", 0))))

        lines.append(
            f"**{row['product_name']}**\n"
            f"  💰 ₹{row['price']}  |  {rating_stars} {row['rating']}/5  |  {stock_badge}"
            f"{offer_badge}\n"
            f"  📦 Brand: {row.get('brand', 'N/A')}  |  Category: {row.get('category', 'N/A')}\n"
        )

    if count > 10:
        lines.append(f"\n*…and {count - 10} more products. Refine your search to narrow down results.*")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point  –  handle_structured_query
# ---------------------------------------------------------------------------

def handle_structured_query(df: pd.DataFrame, query: str) -> dict:
    """
    Process a structured (filter-based) query end-to-end.

    Parameters
    ----------
    df    : pd.DataFrame  –  full product catalog DataFrame
    query : str           –  user query (already classified as 'structured')

    Returns
    -------
    dict compatible with the shape returned by ask_grounded():
        answer       : str
        source_docs  : []     (not used for structured queries)
        scores       : []
        refused      : bool
        refusal_type : str | None
        query_type   : 'structured'   (extra field for UI awareness)
    """
    try:
        filtered = filter_products(df, query)
        answer   = format_structured_response(filtered, query)
        return {
            "answer":       answer,
            "source_docs":  [],
            "scores":       [],
            "refused":      False,
            "refusal_type": None,
            "query_type":   "structured",
        }
    except Exception as exc:
        return {
            "answer":       f"⚠️ Error while filtering products: {exc}",
            "source_docs":  [],
            "scores":       [],
            "refused":      True,
            "refusal_type": "error",
            "query_type":   "structured",
        }
