"""Download and verify local GGUF LLM, embedding, and cross-encoder reranker models."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Avoid sporadic hf_xet hangs on Windows environments
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
from huggingface_hub import HfApi, snapshot_download

LLM_PRESETS = {
    "qwen2.5-1.5b": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
    "qwen2.5-3b": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
    },
}

EMBEDDING_PRESETS = {
    "bge-small-en": "BAAI/bge-small-en-v1.5",
    "all-minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "multilingual-e5": "intfloat/multilingual-e5-base",
}

RERANKER_PRESETS = {
    "ms-marco-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
}


def download_embedding_model(repo_id: str, dest_root: Path) -> Path:
    target_dir = dest_root / repo_id.replace("/", "--")
    if target_dir.exists() and (target_dir / "config.json").exists():
        print(f"[embeddings] Already exists: {target_dir}")
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[embeddings] Downloading {repo_id} -> {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        ignore_patterns=["*.h5", "*.ot", "*.msgpack", "rust_model*", "tf_model*"],
    )
    return target_dir


def download_reranker_model(repo_id: str, dest_root: Path) -> Path:
    target_dir = dest_root / repo_id.replace("/", "--")
    if target_dir.exists() and (target_dir / "config.json").exists():
        print(f"[reranker] Already exists: {target_dir}")
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[reranker] Downloading {repo_id} -> {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        ignore_patterns=["*.h5", "*.ot", "*.msgpack", "rust_model*", "tf_model*"],
    )
    return target_dir


def download_llm_gguf(repo_id: str, filename: str, dest_root: Path) -> Path:
    dest_root.mkdir(parents=True, exist_ok=True)
    # Clean stale partial HF lock cache if any
    cache_dir = dest_root / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    target = dest_root / filename
    if target.exists() and target.stat().st_size > 10 * 1024 * 1024:
        print(f"[llm] Already exists: {target}")
        return target

    api = HfApi()
    try:
        files = api.list_repo_files(repo_id)
        if filename not in files:
            ggufs = [f for f in files if f.lower().endswith(".gguf") and "q4_k_m" in f.lower()]
            if ggufs:
                filename = ggufs[0]
                target = dest_root / filename
    except Exception:
        pass

    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    tmp_path = target.with_suffix(".gguf.part")
    print(f"[llm] Streaming {url} -> {target}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        downloaded = 0
        next_report = 50 * 1024 * 1024
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    mb = downloaded / (1024 * 1024)
                    tot_mb = total / (1024 * 1024) if total else 0
                    print(f"[llm] Downloaded {mb:.0f} MB" + (f" / {tot_mb:.0f} MB" if tot_mb else ""), flush=True)
                    next_report += 50 * 1024 * 1024
    tmp_path.replace(target)
    print(f"[llm] Ready: {target} ({target.stat().st_size / (1024*1024):.1f} MB)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local RAG models for offline execution.")
    parser.add_argument("--llm", default="qwen2.5-1.5b", choices=list(LLM_PRESETS.keys()) + ["none"])
    parser.add_argument("--embedding", default="bge-small-en", choices=list(EMBEDDING_PRESETS.keys()))
    parser.add_argument("--reranker", default="ms-marco-minilm", choices=list(RERANKER_PRESETS.keys()))
    args = parser.parse_args()

    models_dir = PROJECT_ROOT / "models"
    download_embedding_model(EMBEDDING_PRESETS[args.embedding], models_dir / "embeddings")
    download_reranker_model(RERANKER_PRESETS[args.reranker], models_dir / "reranker")
    if args.llm != "none":
        spec = LLM_PRESETS[args.llm]
        download_llm_gguf(spec["repo_id"], spec["filename"], models_dir / "llm")
    print("Model acquisition complete.")


if __name__ == "__main__":
    main()
