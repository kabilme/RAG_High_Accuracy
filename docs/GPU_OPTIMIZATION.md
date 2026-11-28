# GPU Optimization Guide

## Supported GPU Acceleration Paths

1. **NVIDIA GPUs (CUDA)**:
   - Requires verified `torch.cuda.is_available()` and CUDA-enabled `llama-cpp-python` wheel.
   - LLM, embeddings, and cross-encoder reranker automatically execute on `cuda:0`.
   - Layer allocation (`n_gpu_layers`) scales dynamically based on free VRAM and `context_window` KV-cache overhead.
2. **Intel & AMD GPUs on Windows (Vulkan + DirectML)**:
   - Do **not** install CUDA dependencies on Intel or AMD systems.
   - `llama.cpp` uses the **Vulkan** backend (`llama-cpp-python` Vulkan build) for Intel UHD/Arc and AMD Radeon GPUs.
   - Embeddings and cross-encoder reranking use **ONNX Runtime DirectML (`DmlExecutionProvider`)** when `.onnx` model files are present (both `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` ship with ONNX weights).
3. **Apple Silicon (Metal / MPS)**:
   - `llama.cpp` uses Metal; Sentence Transformers & Cross-Encoders use PyTorch `mps`.

## Integrated GPU (iGPU) Best Practices (e.g., Intel UHD Graphics 730)

- Integrated GPUs share system RAM and expose a limited graphics aperture (~2 GB).
- Prefer **Q4_K_M** quantized 1.5B–3B models (e.g., `qwen2.5-1.5b-instruct-q4_k_m.gguf`) so weights + KV cache fit comfortably without exhausting graphics memory.
- If Vulkan prompt processing or DirectML overhead is slower on low-EU iGPUs than a strong modern desktop CPU (e.g., Intel Core i5-12400), compare **Auto** vs **CPU-Only** in the **Evaluation → Run Hardware Benchmark** tab and choose the faster mode per workload.

## OOM & Driver Failure Recovery

- When `gpu_layers = -1` (Auto), `GPUManager` reserves headroom and uses partial layer offloading if full offload exceeds safe VRAM limits.
- On Vulkan/CUDA allocation errors during initialization or inference, `FallbackController` halves GPU layers and reduces batch size, then transparently falls back to CPU-only mode without crashing the backend.

