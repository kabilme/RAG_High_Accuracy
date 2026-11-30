"""Application configuration with environment and persistent SQLite overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_project_root() -> Path:
    """Resolve the repository root directory (parent of backend/)."""
    return Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Centralized, validated application configuration."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=str(get_project_root() / "backend" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application & Server
    app_name: str = "Local High-Accuracy RAG"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ]
    )
    embed_allowed_origins: list[str] = Field(default_factory=lambda: ["*"])
    embed_title: str = "Assistant"

    # Hardware & Execution
    execution_mode: Literal["auto", "gpu_preferred", "cpu_only"] = "auto"
    llm_backend: Literal["auto", "llama_cpp_python", "llama_server"] = "auto"
    cpu_threads: int = Field(default=0, ge=0, le=256)
    gpu_layers: int = Field(default=-1, ge=-1, le=512)

    # Local LLM Inference
    llm_model_path: str = ""
    context_window: int = Field(default=4096, ge=512, le=131072)
    batch_size: int = Field(default=512, ge=32, le=4096)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    max_tokens: int = Field(default=1024, ge=32, le=16384)
    repeat_penalty: float = Field(default=1.18, ge=1.0, le=2.0)
    repeat_last_n: int = Field(default=256, ge=0, le=2048)
    presence_penalty: float = Field(default=0.25, ge=0.0, le=2.0)
    frequency_penalty: float = Field(default=0.2, ge=0.0, le=2.0)

    # Embedding Engine
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: Literal["auto", "cuda", "mps", "dml", "cpu"] = "auto"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # Reranking Engine
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_enabled: bool = True
    reranker_device: Literal["auto", "cuda", "mps", "dml", "cpu"] = "auto"
    reranker_batch_size: int = Field(default=16, ge=1, le=256)

    # Chunking
    chunk_size_tokens: int = Field(default=512, ge=128, le=2048)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=512)
    child_chunk_tokens: int = Field(default=180, ge=64, le=512)
    child_chunk_overlap_tokens: int = Field(default=35, ge=0, le=256)
    min_chunk_tokens: int = Field(default=40, ge=10, le=512)
    max_chunk_tokens: int = Field(default=800, ge=128, le=4096)

    # Retrieval
    dense_top_k: int = Field(default=20, ge=1, le=200)
    bm25_top_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=500)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    rerank_top_k: int = Field(default=8, ge=1, le=50)
    max_context_chunks: int = Field(default=6, ge=1, le=30)
    min_relevance_threshold: float = Field(default=-6.0, ge=-20.0, le=20.0)

    # Ingestion & OCR
    ocr_enabled: bool = True
    ocr_min_chars_per_page: int = Field(default=40, ge=0, le=1000)
    max_upload_size_mb: int = Field(default=100, ge=1, le=2048)

    # Paths (defaults anchored at project root)
    models_dir: str = Field(default_factory=lambda: str(get_project_root() / "models"))
    storage_dir: str = Field(default_factory=lambda: str(get_project_root() / "storage"))
    documents_dir: str = Field(default_factory=lambda: str(get_project_root() / "storage" / "documents"))
    processed_dir: str = Field(default_factory=lambda: str(get_project_root() / "storage" / "processed"))
    vector_db_path: str = Field(default_factory=lambda: str(get_project_root() / "storage" / "vector_db"))
    indexes_dir: str = Field(default_factory=lambda: str(get_project_root() / "storage" / "indexes"))
    sqlite_path: str = Field(default_factory=lambda: str(get_project_root() / "storage" / "sqlite" / "rag.db"))
    evaluation_dir: str = Field(default_factory=lambda: str(get_project_root() / "evaluation"))
    logs_dir: str = Field(default_factory=lambda: str(get_project_root() / "logs"))

    # Security & Logging
    auth_enabled: bool = False
    api_token: str = ""
    offline_only: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def validate_overlap(cls, v: int, info: Any) -> int:
        chunk_size = info.data.get("chunk_size_tokens", 512)
        if v >= chunk_size:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        return v

    @field_validator("max_chunk_tokens")
    @classmethod
    def validate_max_chunk(cls, v: int, info: Any) -> int:
        min_chunk = info.data.get("min_chunk_tokens", 40)
        if v < min_chunk:
            raise ValueError("max_chunk_tokens must be >= min_chunk_tokens")
        return v

    def ensure_directories(self) -> None:
        """Create required local storage, model, log, and evaluation directories."""
        dirs = [
            Path(self.models_dir),
            Path(self.models_dir) / "llm",
            Path(self.models_dir) / "embeddings",
            Path(self.models_dir) / "reranker",
            Path(self.storage_dir),
            Path(self.documents_dir),
            Path(self.processed_dir),
            Path(self.vector_db_path),
            Path(self.indexes_dir),
            Path(self.sqlite_path).parent,
            Path(self.evaluation_dir) / "test_cases",
            Path(self.evaluation_dir) / "reports",
            Path(self.logs_dir),
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

