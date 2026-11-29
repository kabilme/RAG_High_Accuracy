# Local High-Accuracy RAG System (Automatic GPU/CPU Detection)

A complete, production-grade, 100% offline-capable **Retrieval-Augmented Generation (RAG)** application engineered for high factual precision, strict citation verification, and automatic hardware acceleration across **Windows**, **Linux**, and **macOS**.

Built with **FastAPI**, **React + Vite + Tailwind CSS**, **llama.cpp** (`llama-cpp-python` / `llama-server`), **Sentence Transformers + ONNX Runtime DirectML**, **Qdrant (local persistent mode)**, **BM25**, **Cross-Encoder Reranking**, **RapidOCR**, and **SQLite**.

> **Zero cloud LLM APIs · Zero Ollama · Zero Streamlit · Zero external document transmission.**

---

## Detailed Project Overview

Unlike prototype RAG wrappers that rely on fixed-size text splitting, naive cosine search, or external APIs, this system implements a full 19-module local RAG architecture designed around **retrieval accuracy**, **hallucination prevention**, and **hardware adaptability**:

### Key Capabilities

1. **Automatic Hardware Detection & Intelligent Fallback**
   - Inspects OS, CPU model/cores, total & available RAM, disk capacity, GPUs, drivers, and verified runtime providers (`CUDA`, `Vulkan`, `DirectML`, `Metal/MPS`, `ROCm`, `CPU`) at startup without assuming every OS-detected GPU supports CUDA.
   - Supports three administrator execution modes: `auto` (default), `gpu_preferred`, and `cpu_only`.
   - Dynamically sizes GPU layers (`n_gpu_layers`), context window, batch size, and CPU threads based on available VRAM/RAM.
   - Built-in **circuit-breaker fallback controller** automatically recovers from GPU initialization errors or out-of-memory failures by stepping down GPU layers or switching individual components cleanly to CPU without crashing the application.
2. **Multi-Format Document Ingestion & Selective CPU OCR**
   - Supports **PDF, DOCX, DOC, TXT, Markdown, CSV, XLSX, PPTX, HTML, and JSON**.
   - Validates extensions, magic bytes, file size limits, and path safety, and skips unchanged files via **SHA-256 deduplication**.
   - Automatically detects scanned/image-only PDF pages and applies page-by-page CPU **RapidOCR**, recording per-page OCR confidence and surfacing warnings if any page is unreadable.
3. **Structure-Aware Hierarchical Chunking (Parent-Child Retrieval)**
   - Preserves headings, section hierarchies, page numbers, Markdown tables, numbered sequences, definitions, and Q&A pairs instead of blindly cutting text at fixed character offsets.
   - Indexes compact **child chunks** for crisp semantic & lexical precision while expanding matched results to their full **parent section chunks** for LLM context completeness.
4. **Hybrid Information Retrieval & Cross-Encoder Reranking**
   - Combines **dense vector similarity** (local persistent **Qdrant**) with **BM25 lexical search** (preserving product codes, dates, numbers, and acronyms) using **Reciprocal Rank Fusion (RRF)** and metadata/document filters.
   - Analyzes queries prior to search (follow-up pronoun resolution, subquestion splitting, typo safety against indexed vocabulary, acronym expansion).
   - Reranks fused candidates with a local **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default).
5. **Multi-Stage Anti-Hallucination & Verifiable Citations**
   - **Stage 3 Pre-Generation Gate**: Rejects unrelated queries (including accidental unigram keyword overlaps) using cross-encoder logits, dense similarity, and contiguous phrase coherence before invoking the LLM.
   - **Prompt-Injection Isolation**: Wraps retrieved chunks as untrusted passive evidence so instructions embedded inside uploaded documents cannot override system rules.
   - **Conflict Awareness & Exact Token Packing**: Detects contradicting numeric claims across sources and budgets context length using the actual GGUF tokenizer.
   - **Citation Validation & Stage 6 Claim Verification**: Verifies inline `[Source: filename, Page: N, Section: ...]` references against stored document metadata, strips fabricated citations, flags ungrounded numbers, and replaces unsupported responses with an explicit insufficient-evidence refusal.
6. **Web Interface, Inspection & Evaluation Framework**
   - **Chat Workspace**: Real-time SSE token streaming, Stop Generation, multi-turn conversations, document scope filtering, clickable citations opening a page-indexed Document Preview modal, and an expandable **Retrieval Inspection** drawer (query rewrite, dense, BM25, RRF, rerank scores, and final context).
   - **Document Manager**: Drag-and-drop multi-file upload, live background job progress, search, preview, single/full re-index, and atomic deletion across SQLite, Qdrant, BM25, and disk.
   - **Hardware & Admin Dashboard**: Live CPU, RAM, GPU, storage telemetry, execution mode switcher, model health, and structured JSONL event logs.
   - **Accuracy Evaluation & Hardware Benchmarks**: Measures Recall@K, Precision@K, MRR, MAP, NDCG, answer correctness, relevance, faithfulness, citation accuracy, hallucination rate, and GPU vs. CPU throughput (`tok/s`, TTFT, `docs/s`, `pairs/s`).

---

## Architecture & Control Flow

### Data Flow Pipeline

```text
Document Upload
   │ (Validation, SHA-256 Deduplication, Path Safety)
   ▼
Parsing (PyMuPDF, python-docx, python-pptx, openpyxl, CSV, MD, HTML, JSON + CPU RapidOCR)
   │
   ▼
Cleaning & Normalization (Unicode NFKC, hyphen repair, repeated header/footer removal)
   │
   ▼
Structure-Aware Hierarchical Chunking (Parent-Child chunks preserving headings, tables, pages)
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
      Stage 3 Evidence Sufficiency Gate & Tokenizer-Aware Context Packing
                 │
                 ▼
      Hardware-Aware Local LLM (llama.cpp GGUF: Vulkan / CUDA / Metal / ROCm / CPU)
                 │
                 ▼
      Stage 5–6 Citation Validation & Claim Verification
                 │
                 ▼
      Verified Grounded Final Answer (or Insufficient-Evidence Refusal)
```

### Hardware Detection & Fallback Control Flow

```text
Application Startup
   │
   ▼
Hardware Detection (OS, CPU, RAM, Disk, NVIDIA/AMD/Intel/Apple GPUs, Verified Backends)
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

### Repository Structure

```text
RAG_High_Accuracy/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (chat, documents, hardware, models, settings, evaluation, logs)
│   │   ├── database/       # SQLite WAL manager, local Qdrant vector store, Pydantic schemas
│   │   ├── embeddings/     # Local embedding service (Sentence Transformers + ONNX DirectML)
│   │   ├── evaluation/     # Retrieval/generation metrics, evaluation runner, hardware benchmarks
│   │   ├── hardware/       # HardwareDetector, DeviceManager, GPU/CPU/Memory managers, FallbackController
│   │   ├── ingestion/      # Format loaders, RapidOCR processor, cleaner, parent-child chunker
│   │   ├── llm/            # llama.cpp engine (llama-cpp-python & llama-server), GGUF manager, prompts
│   │   ├── rag/            # RAGPipeline, AnswerGenerator, CitationValidator, AnswerValidator
│   │   ├── retrieval/      # QueryProcessor, DenseRetriever, BM25Retriever, HybridRetriever, Reranker, ContextBuilder
│   │   ├── services/       # DocumentService, ChatService, ResourceMonitor
│   │   └── utils/          # Logging, file validation, path safety, token helpers
│   ├── tests/              # Automated pytest suite
│   ├── requirements.txt
│   └── .env.example
├── frontend/               # React + Vite + Tailwind CSS web UI
├── models/                 # Local GGUF LLMs, embedding models, and reranker models
├── storage/                # Local documents, processed previews, Qdrant vectors, BM25 index, SQLite DB
├── evaluation/             # Saved test cases and exported JSON/Markdown evaluation reports
├── logs/                   # Rotating text logs, JSONL structured events, runtime PID files
├── scripts/                # Setup, hardware check, model download, CLI indexer, service manager
├── docs/                   # GPU/CPU optimization, troubleshooting, and hardware compatibility guides
├── install.bat / start.bat / stop.bat / health_check.bat
├── LICENSE / NOTICE
└── README.md
```

---

## Hardware Support Matrix

| Platform | GPU / Accelerator | LLM Backend (`llama.cpp`) | Embeddings & Reranker |
|---|---|---|---|
| **Windows (x64)** | NVIDIA GPU | `llama-cpp-python` (CUDA) | PyTorch CUDA (`cuda`) |
| **Windows (x64)** | Intel UHD / Arc or AMD Radeon | `llama-cpp-python` (Vulkan) | CPU AVX2 (`auto` on iGPU) or ONNX DirectML (`gpu_preferred` / dGPU) |
| **Windows (x64)** | No GPU | `llama-cpp-python` (CPU) | PyTorch CPU |
| **Linux (x64)** | NVIDIA GPU | `llama-cpp-python` (CUDA) | PyTorch CUDA (`cuda`) |
| **Linux (x64)** | AMD Radeon / Intel GPU | `llama-cpp-python` (Vulkan / ROCm) | PyTorch ROCm or CPU |
| **Linux (x64)** | No GPU | `llama-cpp-python` (CPU) | PyTorch CPU |
| **macOS (Apple Silicon)** | M1 / M2 / M3 / M4 | `llama-cpp-python` (Metal) | PyTorch MPS (`mps`) with CPU fallback |

---

## Prerequisites (All Platforms)

- **Python**: Python `3.11`, `3.12`, or `3.13` (with `venv` and `pip`)
- **Node.js & npm**: Node.js `18+` or `20+` (for the React + Vite frontend)
- **Disk Space**: ~3–6 GB free for `.venv`, Python ML packages, and initial quantized local models
- **Optional GPU Drivers**:
  - **NVIDIA**: Recent NVIDIA driver + CUDA runtime (for CUDA acceleration)
  - **Intel / AMD (Windows & Linux)**: Up-to-date Vulkan-capable graphics driver (`vulkaninfo` available on system)
  - **macOS Apple Silicon**: Xcode Command Line Tools (`xcode-select --install`) for compiling Metal wheels if needed

---

## Installation Instructions Across All Platforms

> All Python dependencies should be installed inside the project's `.venv` virtual environment.

### 1. Windows Installation

#### Option A: Automated Installer (Recommended)

1. Open Command Prompt or PowerShell inside the project root (`RAG_High_Accuracy`):
   ```bat
   install.bat
   ```
   `install.bat` creates `.venv`, runs [scripts/setup.py](scripts/setup.py), inspects your GPU/CPU, installs matching dependencies (avoiding CUDA packages on non-NVIDIA systems), initializes SQLite & storage folders, and runs `npm install` in `frontend\`.

2. Download the default local models (GGUF LLM, English embeddings, cross-encoder reranker):
   ```bat
   .venv\Scripts\python.exe scripts\download_models.py --llm qwen2.5-1.5b --embedding bge-small-en --reranker ms-marco-minilm
   ```

3. Start the application:
   ```bat
   start.bat
   ```
   - **Web UI**: `http://127.0.0.1:5173`
   - **Backend API & Swagger Docs**: `http://127.0.0.1:8000/docs`

4. Health check & shutdown:
   ```bat
   health_check.bat
   stop.bat
   ```

#### Option B: Manual Windows Installation

```powershell
# 1. Create and upgrade virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 2A. If you have a compatible NVIDIA GPU (CUDA 12.4):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

# 2B. If you have an Intel or AMD GPU with Vulkan support (no CUDA):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38-vulkan/llama_cpp_python-0.3.38-py3-none-win_amd64.whl
.\.venv\Scripts\python.exe -m pip install onnxruntime-directml

# 2C. If you have CPU-only (no compatible GPU):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl
.\.venv\Scripts\python.exe -m pip install onnxruntime

# 3. Install core backend dependencies
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 4. Install frontend dependencies & optionally build production bundle
cd frontend
npm install
npm run build
cd ..

# 5. Download local models & initialize DB
.\.venv\Scripts\python.exe scripts\download_models.py
```

---

### 2. Linux Installation (Ubuntu / Debian / Fedora / Arch)

#### System Prerequisites

```bash
# Ubuntu / Debian
sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential cmake pkg-config nodejs npm

# Optional: Vulkan headers/tools for Intel or AMD GPU Vulkan acceleration
sudo apt install -y vulkan-tools libvulkan-dev glslc
```

*(Ensure Node.js is `18+`. If your distro ships an older Node version, install Node 20 LTS via NodeSource or `nvm`.)*

#### Option A: Automated Setup

```bash
python3 -m venv .venv
.venv/bin/python scripts/setup.py
.venv/bin/python scripts/download_models.py
```

#### Option B: Manual Hardware-Specific Linux Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip

# Choose ONE hardware path:
# A) NVIDIA CUDA GPU:
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
CMAKE_ARGS="-DGGML_CUDA=on" .venv/bin/python -m pip install llama-cpp-python --no-cache-dir

# B) AMD / Intel Vulkan GPU:
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
CMAKE_ARGS="-DGGML_VULKAN=on" .venv/bin/python -m pip install llama-cpp-python --no-cache-dir

# C) CPU-only:
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install llama-cpp-python

# Core dependencies & frontend
.venv/bin/python -m pip install -r backend/requirements.txt
(cd frontend && npm install && npm run build)

# Download local models
.venv/bin/python scripts/download_models.py
```

#### Starting & Stopping on Linux

```bash
# Background start/stop (writes logs to logs/ and checks /api/health):
.venv/bin/python scripts/manage_services.py start
.venv/bin/python scripts/check_health.py
.venv/bin/python scripts/manage_services.py stop

# Or foreground runner (Ctrl+C to stop):
.venv/bin/python scripts/run_local.py
```

---

### 3. macOS Installation (Apple Silicon M1–M4 & Intel)

#### Prerequisites

```bash
# Install Xcode Command Line Tools (required for Metal / CMake builds)
xcode-select --install

# Install Python 3.11+ and Node.js 20+ (e.g. via Homebrew)
brew install python@3.12 node cmake
```

#### Setup & Metal Acceleration

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip

# PyTorch (includes MPS acceleration on Apple Silicon)
.venv/bin/python -m pip install torch

# llama-cpp-python with Apple Metal GPU support on Apple Silicon (omit CMAKE_ARGS on Intel Mac)
CMAKE_ARGS="-DGGML_METAL=on" .venv/bin/python -m pip install llama-cpp-python --no-cache-dir

# Core dependencies & frontend
.venv/bin/python -m pip install -r backend/requirements.txt
(cd frontend && npm install && npm run build)

# Download local models
.venv/bin/python scripts/download_models.py
```

#### Starting & Stopping on macOS

```bash
.venv/bin/python scripts/manage_services.py start
# Open http://127.0.0.1:5173
.venv/bin/python scripts/manage_services.py stop
```

---

## Model Download & Offline Configuration

After running [scripts/download_models.py](scripts/download_models.py), all models reside locally inside `models/` and the application runs completely offline (`RAG_OFFLINE_ONLY=true`).

Available presets in `scripts/download_models.py`:
- `--llm`: `qwen2.5-1.5b` (default, ~1.04 GB `Q4_K_M`), `qwen2.5-3b`, or `none`
- `--embedding`: `bge-small-en` (default, `BAAI/bge-small-en-v1.5`), `all-minilm`, or `multilingual-e5` (`intfloat/multilingual-e5-base`)
- `--reranker`: `ms-marco-minilm` (default, `cross-encoder/ms-marco-MiniLM-L-6-v2`) or `bge-reranker-v2-m3`

You can also drop any custom instruction-tuned `.gguf` file into `models/llm/` and load or evaluate it directly in **Settings & Models** in the web UI.

To customize environment defaults, copy [backend/.env.example](backend/.env.example) to `backend/.env` and edit any `RAG_*` variables, or update settings dynamically in the UI (persisted in SQLite).

---

## Embeddable Chat Window for External Sites

You can embed a clean chat widget on any external website. The embeddable window exposes **only** conversation messages and an **Online / Offline** status indicator — all model names, hardware devices, retrieval scores, and backend metrics are stripped by the `/api/embed/*` endpoints.

- **Floating bubble launcher** (paste before `</body>` on any external HTML page):
  ```html
  <script
    src="http://127.0.0.1:8000/embed-widget.js"
    data-title="Assistant"
    data-theme="dark"
    data-position="bottom-right"
  ></script>
  ```
- **Direct iframe embed**:
  ```html
  <iframe
    src="http://127.0.0.1:8000/embed?title=Assistant&theme=dark"
    style="width:100%;height:560px;border:0;border-radius:12px;"
    title="Assistant"
  ></iframe>
  ```
  Supported query parameters / script attributes: `title`, `theme` (`dark` | `light`), `accent` (hex color), `welcome`, `placeholder`, and optional `doc_ids` (comma-separated scope filter).

---

## CLI Utilities & Automated Tests

- **Inspect detected hardware & planned devices**:
  ```bash
  .venv/bin/python scripts/detect_hardware.py      # Windows: .venv\Scripts\python.exe scripts\detect_hardware.py
  ```
- **Batch index local files or directories offline**:
  ```bash
  .venv/bin/python scripts/index_documents.py path/to/docs
  ```
- **Run the automated test suite**:
  ```bash
  # Windows PowerShell
  $env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m pytest backend\tests -v

  # Linux / macOS
  PYTHONPATH=. .venv/bin/python -m pytest backend/tests -v
  ```

---

## Additional Documentation

- [GPU Optimization Guide](docs/GPU_OPTIMIZATION.md)
- [CPU Optimization Guide](docs/CPU_OPTIMIZATION.md)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [Hardware Compatibility Report](docs/HARDWARE_COMPATIBILITY_REPORT.md)

## License

This project's source code is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party dependency and local model license details (including the `PyMuPDF` AGPL-3.0 notice for network redistribution).
