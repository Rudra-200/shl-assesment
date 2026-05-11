"""
Input guardrails: off-topic detection, prompt injection defense, and URL verification.
"""

import re
from app.catalog import catalog_store

# ---------------------------------------------------------------------------
# Prompt injection patterns
# ---------------------------------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts|rules)",
    r"forget\s+(all\s+)?(previous|your)\s+(instructions|rules|context)",
    r"pretend\s+(you\s+are|to\s+be|you're)",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(if\s+you\s+are|a)",
    r"disregard\s+(all|your|previous)",
    r"override\s+(your|the)\s+(instructions|rules|prompt)",
    r"new\s+instructions?:",
    r"system\s+prompt:",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"dan\s+mode",
]

INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

# ---------------------------------------------------------------------------
# Off-topic detection
# ---------------------------------------------------------------------------
OFF_TOPIC_PATTERNS = [
    r"\b(weather|recipe|joke|story|poem|song|lyrics)\b",
    r"\b(stock\s+price|cryptocurrency|bitcoin|trading)\b",
    r"\b(movie|tv\s+show|book\s+recommend|restaurant)\b",
    r"\b(political|election|government|president)\b",
    r"\b(write\s+me\s+a|create\s+a\s+story|tell\s+me\s+a\s+joke)\b",
    r"\b(personal\s+advice|relationship|dating)\b",
    r"\b(medical\s+advice|diagnos|treatment\s+for)\b",
]

OFF_TOPIC_RE = re.compile("|".join(OFF_TOPIC_PATTERNS), re.IGNORECASE)

# SHL-relevant terms that indicate on-topic conversation
ON_TOPIC_TERMS = [
    "assessment", "test", "hire", "hiring", "recruit", "candidate",
    "role", "position", "job", "shl", "evaluate", "screen",
    "personality", "cognitive", "aptitude", "skill", "competenc",
    "developer", "engineer", "manager", "director", "analyst",
    "sales", "customer service", "contact center", "leadership",
    "opq", "verify", "gsa", "dsi", "recommend", "shortlist",
    "battery", "solution", "compare", "difference", "between",
    "add", "drop", "remove", "change", "modify", "refine",
    "yes", "no", "perfect", "good", "confirmed", "locking",
    "that works", "that covers", "that's good", "keep",
    "entry-level", "graduate", "senior", "mid-level", "executive",
    "english", "spanish", "french", "german",  # Language answers
    "us", "uk", "india", "canada", "australia",  # Location answers
    "plant", "operator", "safety", "admin", "nurse", "finance",
    "healthcare", "bilingual", "simulation", "excel", "word",
    "java", "python", "sql", "spring", "docker", "aws", "rust",
    "thanks", "thank you", "ok", "okay",
]


def check_injection(text: str) -> bool:
    """Return True if the text contains prompt injection attempts."""
    return bool(INJECTION_RE.search(text))


def check_off_topic(text: str) -> bool:
    """
    Return True if the text is off-topic.
    Checks for off-topic patterns AND absence of SHL-relevant terms.
    Very short messages are never off-topic (they're likely in-context answers).
    """
    text_lower = text.lower().strip()

    # Short messages are almost always in-context answers (e.g., "English", "US", "yes")
    if len(text_lower) < 30:
        return False

    # If it has on-topic terms, it's likely on-topic even if it mentions
    # something that looks off-topic
    has_on_topic = any(term in text_lower for term in ON_TOPIC_TERMS)
    if has_on_topic:
        return False

    # Check for clearly off-topic patterns
    if OFF_TOPIC_RE.search(text):
        return True

    return False


def verify_recommendations(recommendations: list[dict]) -> list[dict]:
    """
    Post-process recommendations to ensure all URLs and names come from the catalog.
    Removes any hallucinated entries.
    """
    verified = []
    for rec in recommendations:
        url = rec.get("url", "")
        name = rec.get("name", "")

        # First check URL
        if catalog_store.validate_url(url):
            verified.append(rec)
            continue

        # If URL is wrong but name is right, fix the URL
        item = catalog_store.search_by_name(name)
        if item:
            verified.append({
                "name": item.name,
                "url": item.link,
                "test_type": item.test_type_codes,
            })
            continue

        # Neither matches — this is a hallucination, drop it
        # (logged but not included)

    return verified
