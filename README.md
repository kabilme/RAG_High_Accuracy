# Local High-Accuracy RAG System (Automatic GPU/CPU Detection)

A complete, production-quality, 100% offline-capable **Retrieval-Augmented Generation (RAG)** application built with **FastAPI**, **React + Vite + Tailwind CSS**, **llama.cpp** (`llama-cpp-python` / `llama-server`), **Sentence Transformers + ONNX Runtime DirectML**, **Qdrant (local persistent mode)**, **BM25**, **Cross-Encoder Reranking**, and **SQLite**.

> **Zero cloud APIs. Zero Ollama. Zero Streamlit. Zero external document transmission.**

---

## Architecture Overview

### Data Flow Pipeline

```text
Document Upload
   │ (Validation, SHA-256 Deduplication, Path Safety)
   ▼
Parsing (PyMuPDF, python-docx, python-pptx, openpyxl, CSV, MD, HTML, JSON + CPU RapidOCR for scanned PDFs)
   │
   ▼
Cleaning & Normalization (Unicode NFKC, hyphen repair, repeated header/footer removal)
   │
   ▼
Structure-Aware Hierarchical Chunking (Parent-Child chunks preserving headings, tables, lists, pages)
   │
   ▼
Hardware-Aware Local Embedding (CUDA / MPS / DirectML / CPU fallback)
   │
   ├───────────────────────────┐
   ▼                           ▼
Qdrant Local Vector DB     BM25 Keyword Index
   │                           │
   └─────────────┬─────────────┘
                 ▼
User Query ──► Query Processing (Follow-up resolution, keywords, subquestions, expansion)
                 │
                 ▼
          Hybrid Retrieval (Dense + BM25 + Reciprocal Rank Fusion + Parent Expansion)
                 │
                 ▼
      Cross-Encoder Reranking (GPU/DirectML/MPS with CPU fallback)
                 │
                 ▼
      Evidence Sufficiency Gate & Tokenizer-Aware Context Construction
                 │
                 ▼
      Hardware-Aware Local LLM (llama.cpp GGUF: Vulkan / CUDA / Metal / ROCm / CPU)
                 │
                 ▼
      Citation Validation & Claim Verification (Strips fabricated citations, checks numbers)
                 │
                 ▼
      Verified Grounded Final Answer
```

### Hardware Detection & Fallback Control Flow

```text
Application Startup
   │
   ▼
Hardware Detection (OS, CPU, RAM, Disk, NVIDIA/AMD/Intel/Apple GPUs, Vulkan/CUDA/DirectML/Metal)
   │
   ▼
Is Compatible GPU & Verified Backend Available?
   │
   ├── YES ──► Initialize GPU / Partial GPU Offload
   │              │
   │              ▼
   │          Initialization & Smoke Check OK?
   │              ├── YES ──► GPU Mode (or Partial Offload)
   │              └── NO  ──► Circuit-Breaker Fallback ──► Retry on CPU
   │
   └── NO  ────────────────────────────────────────────────► CPU-Only Mode
```

---

## Quick Start (Windows)

1. **Install dependencies inside `.venv`** (automatically detects GPU/CPU and avoids unnecessary CUDA packages on non-NVIDIA systems):
   ```bat
   install.bat
   ```
2. **Download local models** (GGUF LLM, embeddings, cross-encoder reranker into `models/`):
   ```bat
   .venv\Scripts\python.exe scripts\download_models.py --llm qwen2.5-1.5b --embedding bge-small-en --reranker ms-marco-minilm
   ```
   Or place any compatible `.gguf` file directly into `models\llm\`.
3. **Start backend and frontend**:
   ```bat
   start.bat
   ```
   - Frontend UI: `http://127.0.0.1:5173`
   - FastAPI Backend & Docs: `http://127.0.0.1:8000/docs`
4. **Health check & stop**:
   ```bat
   health_check.bat
   stop.bat
   ```

## Linux Setup & Usage

```bash
python3 -m venv .venv
.venv/bin/python scripts/setup.py
.venv/bin/python scripts/download_models.py
.venv/bin/python scripts/run_local.py
```

## CLI Tools

- **Detect hardware & planned devices**:
  ```bat
  .venv\Scripts\python.exe scripts\detect_hardware.py
  ```
- **Batch index local files or folders**:
  ```bat
  .venv\Scripts\python.exe scripts\index_documents.py path\to\docs
  ```
- **Run automated test suite**:
  ```bat
  .venv\Scripts\python.exe -m pytest backend\tests -v
  ```

## Additional Documentation

- [Model Download & Configuration](scripts/download_models.py)
- [GPU Optimization Guide](docs/GPU_OPTIMIZATION.md)
- [CPU Optimization Guide](docs/CPU_OPTIMIZATION.md)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [Hardware Compatibility Report](docs/HARDWARE_COMPATIBILITY_REPORT.md)

