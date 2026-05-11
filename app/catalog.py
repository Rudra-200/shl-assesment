"""
Catalog loader, enrichment, and embedding index builder.

Loads the SHL product catalog JSON, normalizes fields, builds
embedding documents, and creates an in-memory FAISS index + metadata lookup.
"""

import json
import re
import logging
import numpy as np

from app.config import CATALOG_PATH, KEY_TO_CODE, EMBEDDING_MODEL, EMBEDDING_DIM

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain-specific keyword augmentation for better semantic retrieval
# ---------------------------------------------------------------------------
DOMAIN_KEYWORDS = {
    "java": "programming backend software engineering JVM developer",
    "python": "programming scripting data science machine learning developer",
    ".net": "dotnet csharp C# microsoft programming backend developer",
    "sql": "database query data relational RDBMS developer",
    "angular": "frontend javascript web UI developer",
    "react": "frontend javascript web UI developer",
    "spring": "java backend framework microservice API developer",
    "docker": "containers devops deployment kubernetes infrastructure",
    "aws": "cloud amazon infrastructure devops deployment",
    "azure": "cloud microsoft infrastructure devops deployment",
    "leadership": "management executive director strategy senior",
    "personality": "behavior workplace style OPQ character traits",
    "contact center": "call center customer service support helpdesk BPO",
    "sales": "selling revenue business development commercial",
    "accounting": "finance bookkeeping financial reporting audit",
    "nursing": "healthcare medical clinical patient care",
    "graduate": "entry-level campus university fresh hire early career",
    "manager": "management supervision team lead people leader",
    "data entry": "typing clerical administrative processing",
    "microsoft": "office word excel outlook MS365 productivity",
    "cognitive": "reasoning ability aptitude intelligence thinking",
    "situational": "judgment SJT scenario workplace decision-making",
}


class CatalogItem:
    """A single enriched catalog entry."""

    __slots__ = (
        "entity_id", "name", "link", "job_levels", "languages",
        "duration", "duration_minutes", "remote", "adaptive",
        "description", "keys", "test_type_codes", "embedding_text",
    )

    def __init__(self, raw: dict):
        self.entity_id: str = raw["entity_id"]
        self.name: str = raw["name"]
        self.link: str = raw["link"]
        self.job_levels: list[str] = raw.get("job_levels", [])
        self.languages: list[str] = raw.get("languages", [])
        self.duration: str = raw.get("duration", "")
        self.duration_minutes: int | None = self._parse_duration(raw.get("duration_raw", ""))
        self.remote: str = raw.get("remote", "")
        self.adaptive: str = raw.get("adaptive", "")
        self.description: str = raw.get("description", "")
        self.keys: list[str] = raw.get("keys", [])
        self.test_type_codes: str = self._compute_test_type_codes()
        self.embedding_text: str = self._build_embedding_text()

    def _parse_duration(self, raw: str) -> int | None:
        """Extract numeric minutes from duration_raw field."""
        if not raw:
            return None
        match = re.search(r"(\d+)", raw)
        return int(match.group(1)) if match else None

    def _compute_test_type_codes(self) -> str:
        """Map keys to single-letter test type codes."""
        codes = []
        for key in self.keys:
            code = KEY_TO_CODE.get(key)
            if code and code not in codes:
                codes.append(code)
        return ",".join(sorted(codes)) if codes else ""

    def _build_embedding_text(self) -> str:
        """Build a rich text document for embedding, augmented with domain keywords."""
        parts = [
            f"Assessment: {self.name}",
            f"Category: {', '.join(self.keys)}",
            f"Description: {self.description}",
            f"Job Levels: {', '.join(self.job_levels)}",
        ]
        if self.duration:
            parts.append(f"Duration: {self.duration}")

        # Add domain keyword augmentation
        name_lower = self.name.lower()
        desc_lower = self.description.lower()
        combined = name_lower + " " + desc_lower
        for trigger, keywords in DOMAIN_KEYWORDS.items():
            if trigger in combined:
                parts.append(f"Related: {keywords}")

        return "\n".join(parts)

    def to_dict(self) -> dict:
        """Serialize for LLM context injection."""
        return {
            "name": self.name,
            "url": self.link,
            "test_type": self.test_type_codes,
            "description": self.description,
            "keys": self.keys,
            "job_levels": self.job_levels,
            "duration": self.duration,
            "languages": self.languages[:5],  # Truncate for prompt brevity
            "remote": self.remote,
            "adaptive": self.adaptive,
        }

    def to_recommendation(self) -> dict:
        """Serialize as a recommendation object."""
        return {
            "name": self.name,
            "url": self.link,
            "test_type": self.test_type_codes,
        }


class CatalogStore:
    """
    Holds the full catalog, FAISS index, and metadata lookup structures.
    Initialized once at application startup.
    """

    def __init__(self):
        self.items: list[CatalogItem] = []
        self.items_by_id: dict[str, CatalogItem] = {}
        self.items_by_name_lower: dict[str, CatalogItem] = {}
        self.url_set: set[str] = set()

        # Metadata indexes for filtering
        self.by_key: dict[str, list[int]] = {}       # key_name → list of indices
        self.by_level: dict[str, list[int]] = {}     # job_level → list of indices
        self.by_language: dict[str, list[int]] = {}  # language → list of indices

        # FAISS index
        self.faiss_index = None
        self.embedder = None

    def load(self):
        """Load catalog from JSON, build embeddings and FAISS index."""
        logger.info("Loading catalog from %s", CATALOG_PATH)

        with open(CATALOG_PATH, "r", encoding="utf-8") as f:
            raw_data = json.loads(f.read(), strict=False)

        # Parse all items
        for raw in raw_data:
            item = CatalogItem(raw)
            idx = len(self.items)
            self.items.append(item)
            self.items_by_id[item.entity_id] = item
            self.items_by_name_lower[item.name.lower()] = item
            self.url_set.add(item.link)

            # Build metadata indexes
            for key in item.keys:
                self.by_key.setdefault(key, []).append(idx)
            for level in item.job_levels:
                self.by_level.setdefault(level, []).append(idx)
            for lang in item.languages:
                self.by_language.setdefault(lang, []).append(idx)

        logger.info("Loaded %d catalog items", len(self.items))

        # Build embeddings and FAISS index
        self._build_index()

    def _build_index(self):
        """Create sentence-transformer embeddings and FAISS flat index."""
        import faiss
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        texts = [item.embedding_text for item in self.items]
        logger.info("Encoding %d catalog items...", len(texts))
        embeddings = self.embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        # Flat inner-product index (since embeddings are normalized, IP == cosine)
        self.faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.faiss_index.add(embeddings)
        logger.info("FAISS index built with %d vectors", self.faiss_index.ntotal)

    def search_vector(self, query: str, top_k: int = 25) -> list[tuple[int, float]]:
        """Semantic vector search. Returns list of (item_index, score)."""
        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        scores, indices = self.faiss_index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for insufficient results
                results.append((int(idx), float(score)))
        return results

    def search_by_name(self, name: str) -> CatalogItem | None:
        """Exact or fuzzy name lookup."""
        # Exact match first
        item = self.items_by_name_lower.get(name.lower())
        if item:
            return item
        # Substring match
        name_lower = name.lower()
        for item_name, item in self.items_by_name_lower.items():
            if name_lower in item_name or item_name in name_lower:
                return item
        return None

    def filter_by_metadata(
        self,
        keys: list[str] | None = None,
        job_levels: list[str] | None = None,
        languages: list[str] | None = None,
    ) -> set[int]:
        """Filter catalog indices by structured metadata. Returns intersection of matches."""
        result_sets = []

        if keys:
            key_indices = set()
            for key in keys:
                key_indices.update(self.by_key.get(key, []))
            if key_indices:
                result_sets.append(key_indices)

        if job_levels:
            level_indices = set()
            for level in job_levels:
                level_indices.update(self.by_level.get(level, []))
            if level_indices:
                result_sets.append(level_indices)

        if languages:
            lang_indices = set()
            for lang in languages:
                lang_indices.update(self.by_language.get(lang, []))
            if lang_indices:
                result_sets.append(lang_indices)

        if not result_sets:
            return set()

        return set.intersection(*result_sets) if len(result_sets) > 1 else result_sets[0]

    def get_catalog_summary(self) -> str:
        """Generate a condensed catalog taxonomy overview for the system prompt."""
        summary_parts = [
            f"SHL Individual Test Solutions Catalog: {len(self.items)} assessments\n",
            "ASSESSMENT CATEGORIES:",
        ]
        for key, indices in sorted(self.by_key.items()):
            summary_parts.append(f"  • {key} ({len(indices)} tests)")

        summary_parts.append("\nJOB LEVELS:")
        for level, indices in sorted(self.by_level.items()):
            summary_parts.append(f"  • {level} ({len(indices)} tests)")

        summary_parts.append(f"\nAll {len(self.items)} assessments have verified catalog URLs.")
        return "\n".join(summary_parts)

    def validate_url(self, url: str) -> bool:
        """Check if a URL belongs to the catalog."""
        return url in self.url_set


# Singleton instance
catalog_store = CatalogStore()
