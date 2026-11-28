"""Pydantic schemas for database entities, hardware telemetry, RAG responses, and evaluation."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


# --- Hardware & Resource Management ---

class GPUInfo(BaseModel):
    index: int = 0
    vendor: str = "Unknown"
    name: str = "Unknown GPU"
    driver_version: str | None = None
    total_vram_mb: int | None = None
    free_vram_mb: int | None = None
    is_integrated: bool = False
    cuda_compatible: bool = False
    cuda_version: str | None = None
    vulkan_supported: bool = False
    directml_supported: bool = False
    sycl_supported: bool = False
    metal_supported: bool = False
    rocm_supported: bool = False
    preferred_backend: str = "cpu"
    notes: str = ""


class HardwareSnapshot(BaseModel):
    os_name: str
    os_version: str
    architecture: str
    python_version: str
    cpu_model: str
    cpu_vendor: str
    physical_cores: int
    logical_cores: int
    cpu_utilization_pct: float
    total_ram_mb: int
    available_ram_mb: int
    ram_utilization_pct: float
    storage_total_gb: float
    storage_free_gb: float
    model_storage_free_gb: float
    gpus: list[GPUInfo] = Field(default_factory=list)
    gpu_available: bool = False
    compatible_backends: list[str] = Field(default_factory=lambda: ["cpu"])
    installed_inference_providers: list[str] = Field(default_factory=list)
    cuda_version: str | None = None
    detected_at: str


class ComponentExecutionPlan(BaseModel):
    component: Literal["llm", "embedding", "reranker"]
    requested_mode: str
    selected_device: str
    backend: str
    fallback_used: bool = False
    fallback_reason: str | None = None
    gpu_layers: int = 0
    threads: int = 4
    batch_size: int = 32
    context_window: int = 4096
    status: Literal["ready", "degraded", "cpu_fallback", "uninitialized", "error"] = "uninitialized"
    error_message: str | None = None


class HardwareProfileRecord(BaseModel):
    hardware_profile_id: str
    cpu_model: str
    total_ram: int
    gpu_model: str | None = None
    total_vram: int | None = None
    selected_backend: str
    inference_device: str
    embedding_device: str
    reranker_device: str
    last_detected_at: str


class ExecutionModeRequest(BaseModel):
    execution_mode: Literal["auto", "gpu_preferred", "cpu_only"]
    gpu_layers: int | None = Field(default=None, ge=-1, le=512)
    cpu_threads: int | None = Field(default=None, ge=0, le=256)
    restart_services: bool = True


# --- Documents & Chunks ---

class DocumentRecord(BaseModel):
    document_id: str
    filename: str
    file_hash: str
    file_path: str
    file_type: str
    file_size_bytes: int = 0
    uploaded_at: str
    processing_status: Literal["queued", "processing", "completed", "failed", "warning"] = "queued"
    processing_error: str | None = None
    page_count: int = 0
    chunk_count: int = 0
    embedding_model: str | None = None
    indexing_status: Literal["pending", "indexed", "failed", "stale"] = "pending"
    ocr_used: bool = False
    ocr_confidence: float | None = None


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    chunk_text: str
    heading: str = ""
    section: str = ""
    page_number: int = 1
    page_end: int = 1
    sequence_number: int = 0
    parent_chunk_id: str | None = None
    is_parent: bool = False
    embedding_model: str = ""
    source_filename: str = ""
    file_hash: str = ""
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionJobStatus(BaseModel):
    job_id: str
    document_id: str
    filename: str
    status: Literal["queued", "processing", "completed", "failed", "skipped_duplicate"]
    stage: str = "queued"
    progress_pct: int = 0
    message: str = ""
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


# --- Chat, Retrieval & Citations ---

class CitationReference(BaseModel):
    citation_id: int
    citation_reference: str
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section: str = ""
    heading: str = ""
    excerpt: str = ""
    relevance_rank: int = 1
    rerank_score: float | None = None
    verified: bool = True


class RetrievedChunkDebug(BaseModel):
    chunk_id: str
    parent_chunk_id: str | None = None
    document_id: str
    filename: str
    page_number: int
    section: str = ""
    heading: str = ""
    text: str
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    selected_for_context: bool = False


class RetrievalInspection(BaseModel):
    original_query: str
    processed_query: str
    rewritten_queries: list[str] = Field(default_factory=list)
    subquestions: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    dense_results: list[RetrievedChunkDebug] = Field(default_factory=list)
    bm25_results: list[RetrievedChunkDebug] = Field(default_factory=list)
    rrf_results: list[RetrievedChunkDebug] = Field(default_factory=list)
    reranked_results: list[RetrievedChunkDebug] = Field(default_factory=list)
    final_context_chunks: list[RetrievedChunkDebug] = Field(default_factory=list)
    retrieval_duration_ms: float = 0.0
    rerank_duration_ms: float = 0.0
    evidence_sufficient: bool = True
    insufficiency_reason: str | None = None
    conflict_detected: bool = False


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    query: str = Field(..., min_length=1, max_length=8000)
    document_ids: list[str] | None = None
    file_types: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    stream: bool = True
    include_inspection: bool = True


class MessageRecord(BaseModel):
    message_id: str
    conversation_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: str
    sources: list[CitationReference] = Field(default_factory=list)
    inspection: RetrievalInspection | None = None
    feedback: int | None = None
    validation_summary: dict[str, Any] | None = None


class ConversationRecord(BaseModel):
    conversation_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class FeedbackRequest(BaseModel):
    feedback: Literal[-1, 0, 1]


# --- Models & Settings ---

class LocalModelInfo(BaseModel):
    name: str
    path: str
    size_mb: float
    quantization: str | None = None
    estimated_ram_mb: float
    estimated_vram_mb: float
    fits_ram: bool
    fits_vram: bool
    recommended_gpu_layers: int
    recommended_context: int
    suitability: Literal["optimal", "good_cpu", "partial_gpu", "too_large"]
    notes: str = ""
    active: bool = False


class SettingsUpdateRequest(BaseModel):
    execution_mode: Literal["auto", "gpu_preferred", "cpu_only"] | None = None
    llm_backend: Literal["auto", "llama_cpp_python", "llama_server"] | None = None
    llm_model_path: str | None = None
    cpu_threads: int | None = Field(default=None, ge=0, le=256)
    gpu_layers: int | None = Field(default=None, ge=-1, le=512)
    context_window: int | None = Field(default=None, ge=512, le=131072)
    batch_size: int | None = Field(default=None, ge=32, le=4096)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    max_tokens: int | None = Field(default=None, ge=32, le=16384)
    repeat_penalty: float | None = Field(default=None, ge=1.0, le=2.0)
    embedding_model: str | None = None
    embedding_device: Literal["auto", "cuda", "mps", "dml", "cpu"] | None = None
    reranker_model: str | None = None
    reranker_enabled: bool | None = None
    reranker_device: Literal["auto", "cuda", "mps", "dml", "cpu"] | None = None
    chunk_size_tokens: int | None = Field(default=None, ge=128, le=2048)
    chunk_overlap_tokens: int | None = Field(default=None, ge=0, le=512)
    dense_top_k: int | None = Field(default=None, ge=1, le=200)
    bm25_top_k: int | None = Field(default=None, ge=1, le=200)
    rerank_top_k: int | None = Field(default=None, ge=1, le=50)
    max_context_chunks: int | None = Field(default=None, ge=1, le=30)
    ocr_enabled: bool | None = None
    sqlite_path: str | None = None
    documents_dir: str | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = None


# --- Evaluation ---

class EvaluationTestCase(BaseModel):
    case_id: str | None = None
    question: str = Field(..., min_length=1)
    expected_answer: str = ""
    expected_document: str = ""
    expected_page_or_section: str = ""
    relevant_supporting_text: str = ""
    category: str = "exact_factual"
    expect_insufficient_evidence: bool = False


class EvaluationCaseResult(BaseModel):
    case_id: str
    question: str
    category: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    map_score: float
    ndcg: float
    answer_correctness: float
    answer_relevance: float
    faithfulness: float
    citation_accuracy: float
    evidence_coverage: float
    hallucination_detected: bool
    insufficient_evidence_handled: bool
    latency_ms: float
    generated_answer: str = ""
    retrieved_sources: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    report_id: str
    created_at: str
    hardware_mode: str
    llm_device: str
    embedding_device: str
    reranker_device: str
    total_cases: int
    retrieval_summary: dict[str, float]
    generation_summary: dict[str, float]
    avg_latency_ms: float
    cases: list[EvaluationCaseResult] = Field(default_factory=list)


class BenchmarkResult(BaseModel):
    benchmark_id: str
    created_at: str
    hardware_mode: str
    embedding_docs_per_sec: float
    embedding_device: str
    rerank_pairs_per_sec: float
    reranker_device: str
    llm_tokens_per_sec: float
    llm_device: str
    llm_ttft_ms: float
    indexing_time_ms: float
    end_to_end_query_latency_ms: float
    ram_used_mb: float
    vram_used_mb: float | None = None
    notes: str = ""

