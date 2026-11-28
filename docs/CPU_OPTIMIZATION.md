# CPU Optimization Guide

## When CPU Mode Is Used

- No dedicated or Vulkan/Metal/CUDA-capable GPU is detected.
- Administrator sets **Execution Mode** to `cpu_only` in the Hardware Dashboard or Settings.
- A GPU initialization or OOM error triggers `FallbackController` CPU fallback.

## Tuning Recommendations

1. **Thread Allocation (`cpu_threads = 0` Auto)**:
   - Uses physical CPU core count (e.g., 6 threads on a 6P/12T CPU) rather than hyper-threaded logical core saturation, maximizing AVX2 GEMM throughput while keeping UI/API responsive.
2. **Quantization Selection**:
   - **Q4_K_M** provides the highest accuracy-per-byte balance for CPU inference.
   - Smaller 1.5B–3B instruction models + strong hybrid retrieval + cross-encoder reranking routinely outperform ungrounded 7B–13B models on accuracy and latency.
3. **Context Window Sizing**:
   - Keep `context_window = 4096` and `max_context_chunks = 6` to keep prompt prefill fast on CPU while preserving high evidence completeness.
4. **OCR Performance**:
   - CPU OCR (`RapidOCR`) only runs on PDF pages where selectable text falls below `ocr_min_chars_per_page` (default `40` characters), avoiding wasted CPU cycles on digital PDFs.

