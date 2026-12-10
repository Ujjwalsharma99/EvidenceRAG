"""Application settings, loaded from environment variables or a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # --- Gemini ---
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash"
    gemini_embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768

    # --- Storage ---
    data_dir: Path = BASE_DIR / "data"
    qdrant_collection: str = "evidence_chunks"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0, le=120)

    # --- Chunking ---
    chunk_size: int = 900          # characters per chunk
    chunk_overlap: int = 150       # characters shared between neighbouring chunks

    # --- Retrieval ---
    bm25_top_k: int = 20
    dense_top_k: int = 20
    rrf_k: int = 60                # Reciprocal Rank Fusion constant
    rerank_top_n: int = 30         # candidates sent to the reranker
    final_top_k: int = 6           # chunks passed to the LLM
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Supabase Auth ---
    supabase_url: str = ""
    supabase_publishable_key: str = ""
    max_upload_mb: int = Field(default=50, ge=1, le=50)
    enable_tenant_rag: bool = False

    # --- Offline mode (tests / demo without API key) ---
    offline: bool = False          # hashing embedder + extractive answerer

    # --- API ---
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5174,http://localhost:5174"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def store_path(self) -> Path:
        return self.data_dir / "chunks.json"

    @property
    def uploads_path(self) -> Path:
        return self.data_dir / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
