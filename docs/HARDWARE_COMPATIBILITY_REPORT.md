# Hardware Compatibility Report (Local Workstation Verification)

## Inspected Target Machine

| Property | Detected Value |
|---|---|
| **Operating System** | Windows 11 (`Windows-11-10.0.26300-SP0`, `AMD64`) |
| **Python Runtime** | Python `3.13.5` inside `.venv` |
| **CPU** | 12th Gen Intel(R) Core(TM) i5-12400 (6 physical cores / 12 logical processors) |
| **System RAM** | 65,309 MB (~63.8 GB) total (~54 GB available) |
| **Storage (`D:\`)** | 312.5 GiB total (~68+ GiB free) |
| **GPU** | Intel(R) UHD Graphics 730 (Integrated GPU, Driver `32.0.101.7082`, Vulkan `1.4.323`) |
| **CUDA Status** | Not available (`cuda_compatible = false`) — no NVIDIA hardware installed |
| **Verified Backends** | `vulkan` (`llama_cpp_python` 0.3.38 Vulkan), `directml` (`onnxruntime-directml` 1.24.4), `cpu` (`torch` CPU + `llama.cpp` CPU) |

## Measured Benchmark Comparison (Observed on Target Workstation)

| Execution Mode | LLM (`qwen2.5-1.5b-instruct-q4_k_m.gguf`) | Embeddings (`BAAI/bge-small-en-v1.5`) | Reranker (`ms-marco-MiniLM-L-6-v2`) |
|---|---|---|---|
| **GPU-Preferred (`vulkan` + `dml`)** | `vulkan:0` (`ngl=32`): **362.9 ms TTFT**, `14.36 tok/s` | `dml`: `35.27 docs/s` | `dml`: `33.08 pairs/s` |
| **CPU-Only (`cpu`)** | `cpu` (`6 threads`): `1271.9 ms TTFT`, **18.77 tok/s** | `cpu`: **178.56 docs/s** | `cpu`: **297.57 pairs/s** |

## Optimal Automatic (`auto`) Configuration

- **PyTorch**: CPU-only wheel (`torch+cpu`, zero unnecessary CUDA packages).
- **Local LLM (`llama.cpp`)**: `llama-cpp-python` on **Vulkan (`vulkan:0`)** for fast prompt prefill (**3.5x faster TTFT**), with automatic progressive layer reduction and CPU fallback (`6` physical threads).
- **Embeddings & Cross-Encoder Reranker**: On integrated GPUs (`is_integrated = true`), `auto` routes small encoder workloads to **CPU AVX2** (~5–9x faster than iGPU DirectML and reserves the 2,047 MB graphics memory aperture for the LLM); discrete GPUs or `gpu_preferred` mode enable **CUDA / DirectML** across all components.
- **OCR**: CPU `RapidOCR` triggered selectively on scanned PDF pages only.
