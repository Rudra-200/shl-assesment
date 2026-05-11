"""
Hybrid retrieval system: combines FAISS vector search with metadata filtering.

Given a user's conversation history, extracts search signals and retrieves
the most relevant catalog items for the LLM prompt context.
"""

import logging
from app.catalog import catalog_store, CatalogItem
from app.config import VECTOR_TOP_K, METADATA_BOOST, FINAL_CONTEXT_ITEMS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Signal extraction helpers
# ---------------------------------------------------------------------------

# Job level detection patterns
LEVEL_PATTERNS = {
    "entry-level": ["Entry-Level"],
    "entry level": ["Entry-Level"],
    "junior": ["Entry-Level"],
    "graduate": ["Graduate"],
    "fresh": ["Graduate", "Entry-Level"],
    "campus": ["Graduate"],
    "mid-level": ["Mid-Professional"],
    "mid level": ["Mid-Professional"],
    "mid-professional": ["Mid-Professional"],
    "senior": ["Mid-Professional", "Professional Individual Contributor"],
    "experienced": ["Mid-Professional", "Professional Individual Contributor"],
    "manager": ["Manager", "Front Line Manager"],
    "supervisor": ["Supervisor", "Front Line Manager"],
    "director": ["Director"],
    "executive": ["Executive", "Director"],
    "cxo": ["Executive", "Director"],
    "c-suite": ["Executive", "Director"],
    "leadership": ["Director", "Executive", "Manager"],
    "general population": ["General Population"],
}

# Assessment category detection patterns
CATEGORY_PATTERNS = {
    "personality": ["Personality & Behavior"],
    "behavior": ["Personality & Behavior"],
    "behavioural": ["Personality & Behavior"],
    "opq": ["Personality & Behavior"],
    "cognitive": ["Ability & Aptitude"],
    "reasoning": ["Ability & Aptitude"],
    "aptitude": ["Ability & Aptitude"],
    "ability": ["Ability & Aptitude"],
    "verify": ["Ability & Aptitude"],
    "numerical": ["Ability & Aptitude"],
    "verbal": ["Ability & Aptitude"],
    "knowledge": ["Knowledge & Skills"],
    "technical": ["Knowledge & Skills"],
    "skills test": ["Knowledge & Skills"],
    "programming": ["Knowledge & Skills"],
    "coding": ["Knowledge & Skills"],
    "situational": ["Biodata & Situational Judgment"],
    "sjt": ["Biodata & Situational Judgment"],
    "judgment": ["Biodata & Situational Judgment"],
    "simulation": ["Simulations"],
    "competenc": ["Competencies"],
    "development": ["Development & 360"],
    "360": ["Development & 360"],
    "exercise": ["Assessment Exercises"],
}


def _extract_search_signals(messages: list[dict]) -> dict:
    """
    Extract structured search signals from the full conversation history.

    Returns:
        {
            "query_text": str,           # Combined text for vector search
            "job_levels": list[str],      # Detected job levels
            "categories": list[str],      # Detected assessment categories
            "named_assessments": list[str], # Specific assessment names mentioned
            "languages": list[str],       # Language requirements
        }
    """
    # Combine all messages into searchable text
    all_text = " ".join(m["content"] for m in messages).lower()

    # Focus query on user messages for vector search
    user_texts = [m["content"] for m in messages if m["role"] == "user"]
    query_text = " ".join(user_texts[-3:])  # Last 3 user messages for recency

    # Detect job levels
    detected_levels = set()
    for pattern, levels in LEVEL_PATTERNS.items():
        if pattern in all_text:
            detected_levels.update(levels)

    # Detect categories
    detected_categories = set()
    for pattern, categories in CATEGORY_PATTERNS.items():
        if pattern in all_text:
            detected_categories.update(categories)

    # Detect named assessments (check against catalog)
    named_assessments = []
    for item in catalog_store.items:
        name_lower = item.name.lower()
        # Check for exact or near-exact name mentions
        if len(name_lower) > 3 and name_lower in all_text:
            named_assessments.append(item.name)
        # Also check for common short names
        for short_name in _extract_short_names(item.name):
            if short_name in all_text:
                named_assessments.append(item.name)
                break

    # Detect language requirements
    detected_languages = []
    language_terms = {
        "spanish": "Latin American Spanish",
        "french": "French",
        "german": "German",
        "portuguese": "Portuguese",
        "chinese": "Chinese Simplified",
        "japanese": "Japanese",
        "dutch": "Dutch",
        "italian": "Italian",
    }
    for term, lang in language_terms.items():
        if term in all_text:
            detected_languages.append(lang)

    return {
        "query_text": query_text,
        "job_levels": list(detected_levels),
        "categories": list(detected_categories),
        "named_assessments": list(set(named_assessments)),
        "languages": detected_languages,
    }


def _extract_short_names(name: str) -> list[str]:
    """Extract commonly used abbreviations or short forms of assessment names."""
    short_names = []
    # Handle known abbreviations
    abbreviations = {
        "Occupational Personality Questionnaire OPQ32r": ["opq32r", "opq"],
        "Global Skills Assessment": ["gsa"],
        "Global Skills Development Report": ["gsa development", "gsdr"],
        "SHL Verify Interactive G+": ["verify g+", "verify interactive"],
        "Dependability and Safety Instrument (DSI)": ["dsi"],
        "Motivation Questionnaire": ["mq"],
    }
    if name in abbreviations:
        short_names.extend(abbreviations[name])
    return short_names


def retrieve_relevant_items(
    messages: list[dict],
    top_k: int = FINAL_CONTEXT_ITEMS,
) -> list[CatalogItem]:
    """
    Hybrid retrieval: combines vector search with metadata filtering.

    Args:
        messages: Full conversation history as list of {"role": ..., "content": ...}
        top_k: Maximum number of items to return

    Returns:
        List of CatalogItem objects, ranked by relevance
    """
    signals = _extract_search_signals(messages)
    logger.info("Search signals: levels=%s, categories=%s, named=%d",
                signals["job_levels"], signals["categories"], len(signals["named_assessments"]))

    # --- 1. Vector search ---
    vector_results = catalog_store.search_vector(signals["query_text"], top_k=VECTOR_TOP_K)
    vector_scores = {idx: score for idx, score in vector_results}

    # --- 2. Metadata filter ---
    metadata_matches = catalog_store.filter_by_metadata(
        keys=signals["categories"] or None,
        job_levels=signals["job_levels"] or None,
        languages=signals["languages"] or None,
    )

    # --- 3. Named assessment exact matches (highest priority) ---
    named_items = []
    named_indices = set()
    for name in signals["named_assessments"]:
        item = catalog_store.search_by_name(name)
        if item:
            idx = catalog_store.items.index(item)
            named_items.append(item)
            named_indices.add(idx)

    # --- 4. Merge and score ---
    all_candidate_indices = set(vector_scores.keys()) | metadata_matches | named_indices
    scored = []

    for idx in all_candidate_indices:
        score = 0.0

        # Vector similarity score (0 to 1)
        if idx in vector_scores:
            score += vector_scores[idx]

        # Metadata match boost
        if idx in metadata_matches:
            score += METADATA_BOOST

        # Named assessment boost (very high priority)
        if idx in named_indices:
            score += 1.0

        scored.append((idx, score))

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top-K items
    result_items = []
    for idx, score in scored[:top_k]:
        result_items.append(catalog_store.items[idx])

    logger.info("Retrieved %d items (from %d candidates)", len(result_items), len(scored))
    return result_items


def retrieve_for_comparison(names: list[str]) -> list[CatalogItem]:
    """
    Retrieve specific named assessments for comparison queries.

    Args:
        names: List of assessment names to compare

    Returns:
        List of CatalogItem objects found by name
    """
    items = []
    for name in names:
        item = catalog_store.search_by_name(name)
        if item:
            items.append(item)
    return items
