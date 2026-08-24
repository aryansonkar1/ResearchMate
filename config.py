"""
ResearchMate configuration.

All tunable parameters live here so the rest of the codebase never hard-codes
magic numbers. Values can be overridden via environment variables (see
.env.example) which makes the app easy to run in different environments.
"""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv(override=True)
# Force Streamlit to rebuild cache


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # --- LLM (Groq) ---
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama3-8b-8192"))
    llm_max_tokens: int = _env_int("LLM_MAX_TOKENS", 1500)

    # --- Embedding / reranking models (downloaded from HuggingFace at runtime) ---
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    cross_encoder_model: str = field(
        default_factory=lambda: os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # --- Chunking ---
    chunk_size_words: int = _env_int("CHUNK_SIZE_WORDS", 220)
    chunk_overlap_words: int = _env_int("CHUNK_OVERLAP_WORDS", 40)
    heading_font_ratio: float = _env_float("HEADING_FONT_RATIO", 1.15)  # heading size vs median body size
    heading_max_words: int = _env_int("HEADING_MAX_WORDS", 14)

    # --- Retrieval ---
    dense_top_k: int = _env_int("DENSE_TOP_K", 20)
    sparse_top_k: int = _env_int("SPARSE_TOP_K", 20)
    rrf_k: int = _env_int("RRF_K", 60)  # reciprocal rank fusion constant
    rerank_top_k: int = _env_int("RERANK_TOP_K", 12)
    final_evidence_k: int = _env_int("FINAL_EVIDENCE_K", 6)

    # --- Evidence sufficiency / query expansion ---
    min_evidence_score: float = _env_float("MIN_EVIDENCE_SCORE", -2.0)
    sufficiency_score_floor: float = _env_float("SUFFICIENCY_SCORE_FLOOR", 0.15)
    max_query_expansions: int = _env_int("MAX_QUERY_EXPANSIONS", 3)
    max_retrieval_rounds: int = _env_int("MAX_RETRIEVAL_ROUNDS", 2)

    # --- Storage ---
    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", "data"))

    @property
    def uploads_dir(self) -> str:
        return os.path.join(self.data_dir, "uploads")

    @property
    def index_dir(self) -> str:
        return os.path.join(self.data_dir, "index")


settings = Settings()

os.makedirs(settings.uploads_dir, exist_ok=True)
os.makedirs(settings.index_dir, exist_ok=True)
