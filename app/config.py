"""Configuration settings for the SHL Assessment Recommender."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM Settings ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"

# --- Embedding Settings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# --- Retrieval Settings ---
VECTOR_TOP_K = 25  # How many items to retrieve via vector search
METADATA_BOOST = 0.3  # Weight for metadata match score
FINAL_CONTEXT_ITEMS = 15  # Max items to inject into LLM prompt

# --- Catalog ---
CATALOG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Data", "shl_product_catelog.json")

# --- API Settings ---
MAX_RECOMMENDATIONS = 10
MAX_CONVERSATION_TURNS = 8
LLM_TIMEOUT_SECONDS = 25  # Leave 5s buffer from the 30s API timeout

# --- Test Type Code Mapping ---
KEY_TO_CODE = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Simulations": "S",
}
