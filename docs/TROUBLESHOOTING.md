# Troubleshooting Guide

## 1. Local LLM Status Shows `missing`
- Ensure at least one `.gguf` model exists inside `models/llm/`.
- Run:
  ```bat
  .venv\Scripts\python.exe scripts\download_models.py --llm qwen2.5-1.5b
  ```
- Or select a custom local `.gguf` file path in **Settings & Models**.

## 2. GPU Initialization Failed / Switched to CPU Fallback
- Check **Hardware & Admin → Recent Structured Events** for the exact Vulkan/CUDA/DirectML message.
- Verify GPU drivers are up to date and `vulkaninfo --summary` lists your GPU on Windows/Linux.
- You can force CPU operation anytime via **Execution Mode → CPU ONLY** and restart services safely without losing indexed data.

## 3. Embedding Model Changed & Queries Fail with Mismatch
- Never mix vectors from incompatible embedding dimensions/models in Qdrant.
- Use **Settings → Save & Apply Settings** (which automatically runs controlled re-indexing) or click **Documents → Re-index All**.

## 4. Scanned PDF Shows Warning or Fails
- Verify `ocr_enabled` is checked in **Settings**.
- Ensure the PDF is not password-encrypted (`needs_pass`).
- Check the **Document Preview** modal to inspect OCR-extracted text and recorded OCR confidence per page.

## 5. Slow Frontend / Port Conflicts
- Backend defaults to `127.0.0.1:8000` and Vite frontend to `127.0.0.1:5173`.
- Run `stop.bat` to terminate stale background processes, then `start.bat` and `health_check.bat`.

