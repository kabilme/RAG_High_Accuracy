"""Local GGUF inference engine powered by llama.cpp with GPU/CPU fallback and streaming."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import httpx

from backend.app.config import AppSettings
from backend.app.hardware.device_manager import DeviceManager
from backend.app.hardware.gpu_manager import GPUManager
from backend.app.llm.model_manager import LLMModelManager
from backend.app.utils.helpers import (
    deduplicate_repetitions,
    estimate_tokens,
    has_repetition_loop,
)

logger = logging.getLogger(__name__)


class LlamaEngine:
    """Manages local GGUF loading, tokenization, streaming chat completion, and OOM recovery."""

    def __init__(self, settings: AppSettings, device_manager: DeviceManager) -> None:
        self.settings = settings
        self.device_manager = device_manager
        self.model_manager = LLMModelManager(settings, device_manager)
        self._llm: Any = None
        self._server_proc: subprocess.Popen | None = None
        self._server_url: str | None = None
        self._lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}

        self.active_model_path: str = ""
        self.active_model_name: str = ""
        self.active_device: str = "uninitialized"
        self.active_backend: str = "uninitialized"
        self.active_gpu_layers: int = 0
        self.active_threads: int = 4
        self.active_context_window: int = settings.context_window
        self.status: str = "unloaded"
        self.last_error: str | None = None

    def load_model(self, model_path: str | None = None) -> bool:
        """Load a GGUF model using hardware-aware GPU layers with automatic CPU fallback."""
        with self._lock:
            self.unload()
            snap = self.device_manager.snapshot

            if model_path:
                chosen_path = Path(model_path)
                if not chosen_path.exists():
                    self.status = "missing"
                    self.last_error = f"Model file not found: {chosen_path.name}"
                    logger.warning(self.last_error)
                    return False
                fits, msg = self.device_manager.memory_manager.check_model_fits_system(
                    chosen_path, snap, self.settings.context_window
                )
                if not fits:
                    self.status = "error"
                    self.last_error = msg
                    logger.error(msg)
                    return False
                size_mb = chosen_path.stat().st_size / (1024 * 1024)
            else:
                best = self.model_manager.select_best_model()
                if best is None:
                    self.status = "missing"
                    self.last_error = "No compatible local .gguf model found in models/llm/."
                    logger.warning(self.last_error)
                    return False
                chosen_path = Path(best.path)
                size_mb = best.size_mb

            plans = self.device_manager.build_execution_plans(model_size_mb=size_mb)
            llm_plan = plans["llm"]
            threads = llm_plan.threads
            ctx = llm_plan.context_window
            batch = llm_plan.batch_size
            gpu_layers = llm_plan.gpu_layers

            # Try GPU (with progressive partial offload reduction on OOM) then CPU fallback
            allow_gpu = (
                self.settings.execution_mode != "cpu_only"
                and gpu_layers > 0
                and self.device_manager.fallback_controller.should_try_gpu("llm")
            )

            if allow_gpu:
                attempt_layers = [gpu_layers]
                if gpu_layers > 12:
                    attempt_layers.append(max(4, gpu_layers // 2))
                for idx, ngl in enumerate(attempt_layers):
                    cur_batch = batch if idx == 0 else min(batch, 256)
                    cur_ctx = ctx if idx == 0 else min(ctx, 3072)
                    try:
                        self._init_backend(chosen_path, ngl, threads, cur_ctx, cur_batch)
                        self._set_active_state(
                            chosen_path,
                            device=llm_plan.selected_device,
                            backend=llm_plan.backend,
                            gpu_layers=ngl,
                            threads=threads,
                            ctx=cur_ctx,
                            status="ready",
                            error=None,
                        )
                        llm_plan.gpu_layers = ngl
                        llm_plan.status = "ready"
                        return True
                    except Exception as exc:
                        self.device_manager.fallback_controller.record_gpu_failure("llm", exc)
                        self.unload()
                        if not GPUManager.is_oom_error(exc):
                            break

            # CPU fallback path (always attempted)
            try:
                self._init_backend(chosen_path, 0, threads, ctx, min(batch, 512))
                fb_reason = self.device_manager.fallback_controller.get_state("llm").last_error
                used_fb = bool(allow_gpu and fb_reason)
                self._set_active_state(
                    chosen_path,
                    device="cpu",
                    backend="llama.cpp-cpu",
                    gpu_layers=0,
                    threads=threads,
                    ctx=ctx,
                    status="cpu_fallback" if used_fb else "ready",
                    error=fb_reason if used_fb else None,
                )
                llm_plan.selected_device = "cpu"
                llm_plan.backend = "llama.cpp-cpu"
                llm_plan.gpu_layers = 0
                llm_plan.fallback_used = used_fb
                llm_plan.fallback_reason = fb_reason if used_fb else llm_plan.fallback_reason
                llm_plan.status = "cpu_fallback" if used_fb else "ready"
                return True
            except Exception as cpu_exc:
                self.status = "error"
                self.last_error = f"Failed to load GGUF model on CPU: {cpu_exc}"
                llm_plan.status = "error"
                llm_plan.error_message = self.last_error
                logger.error(self.last_error)
                return False

    def _init_backend(
        self,
        model_path: Path,
        n_gpu_layers: int,
        n_threads: int,
        n_ctx: int,
        n_batch: int,
    ) -> None:
        if self.settings.llm_backend == "llama_server":
            self._start_llama_server(model_path, n_gpu_layers, n_threads, n_ctx, n_batch)
            return

        try:
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=str(model_path),
                n_gpu_layers=n_gpu_layers,
                n_ctx=n_ctx,
                n_batch=n_batch,
                n_threads=n_threads,
                n_threads_batch=n_threads,
                last_n_tokens_size=self.settings.repeat_last_n,
                verbose=False,
            )
            # Quick smoke verification on GPU offload so silent init failures are caught immediately
            if n_gpu_layers != 0:
                _ = self._llm.tokenize(b"ok")
        except ImportError:
            # Automatic fallback to llama-server binary if llama-cpp-python isn't present
            self._start_llama_server(model_path, n_gpu_layers, n_threads, n_ctx, n_batch)

    def _start_llama_server(
        self,
        model_path: Path,
        n_gpu_layers: int,
        n_threads: int,
        n_ctx: int,
        n_batch: int,
    ) -> None:
        bin_path = self.device_manager.detector._find_llama_server_binary()
        if not bin_path:
            raise RuntimeError("Neither llama-cpp-python nor llama-server binary is available.")
        port = 8089
        cmd = [
            bin_path,
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(n_ctx),
            "-b", str(n_batch),
            "-t", str(n_threads),
            "-ngl", str(n_gpu_layers),
        ]
        self._server_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._server_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 45.0
        while time.time() < deadline:
            if self._server_proc.poll() is not None:
                stderr = (self._server_proc.stderr.read() or b"").decode("utf-8", "ignore")
                raise RuntimeError(f"llama-server exited early: {stderr[-400:]}")
            try:
                r = httpx.get(f"{self._server_url}/health", timeout=1.5)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError("Timed out waiting for llama-server health endpoint.")

    def _set_active_state(
        self,
        model_path: Path,
        device: str,
        backend: str,
        gpu_layers: int,
        threads: int,
        ctx: int,
        status: str,
        error: str | None,
    ) -> None:
        self.active_model_path = str(model_path)
        self.active_model_name = model_path.name
        self.active_device = device
        self.active_backend = backend
        self.active_gpu_layers = gpu_layers
        self.active_threads = threads
        self.active_context_window = ctx
        self.status = status
        self.last_error = error
        logger.info(
            "LLM ready: model=%s device=%s backend=%s ngl=%d threads=%d ctx=%d",
            self.active_model_name,
            device,
            backend,
            gpu_layers,
            threads,
            ctx,
        )

    def unload(self) -> None:
        if self._llm is not None:
            try:
                close_fn = getattr(self._llm, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception:
                pass
            self._llm = None
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=5)
            except Exception:
                try:
                    self._server_proc.kill()
                except Exception:
                    pass
            self._server_proc = None
            self._server_url = None
        self.status = "unloaded"
        self.device_manager.memory_manager.cleanup_memory()

    def is_ready(self) -> bool:
        return self._llm is not None or (
            self._server_proc is not None and self._server_proc.poll() is None
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens using the actual GGUF tokenizer when loaded."""
        if not text:
            return 0
        if self._llm is not None:
            try:
                return len(self._llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False))
            except Exception:
                pass
        if self._server_url:
            try:
                r = httpx.post(f"{self._server_url}/tokenize", json={"content": text}, timeout=3.0)
                if r.status_code == 200:
                    return len(r.json().get("tokens", []))
            except Exception:
                pass
        return estimate_tokens(text)

    def register_stream(self, stream_id: str) -> threading.Event:
        ev = threading.Event()
        self._cancel_events[stream_id] = ev
        return ev

    def cancel_stream(self, stream_id: str) -> bool:
        ev = self._cancel_events.get(stream_id)
        if ev:
            ev.set()
            return True
        return False

    def cleanup_stream(self, stream_id: str) -> None:
        self._cancel_events.pop(stream_id, None)

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        repeat_penalty: float | None = None,
    ) -> str:
        """Run synchronous chat completion with automatic GPU OOM -> CPU recovery."""
        raw = "".join(
            self.stream_generate(
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                repeat_penalty=repeat_penalty,
            )
        )
        return deduplicate_repetitions(raw)

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        repeat_penalty: float | None = None,
        stream_id: str | None = None,
    ) -> Iterator[str]:
        """Yield generated tokens incrementally with cancellation and GPU runtime fallback."""
        if not self.is_ready():
            loaded = self.load_model(self.settings.llm_model_path or None)
            if not loaded:
                raise RuntimeError(self.last_error or "Local LLM model is not loaded.")

        temp = self.settings.temperature if temperature is None else temperature
        tp = self.settings.top_p if top_p is None else top_p
        mt = self.settings.max_tokens if max_tokens is None else max_tokens
        rp = self.settings.repeat_penalty if repeat_penalty is None else repeat_penalty
        cancel_event = self.register_stream(stream_id) if stream_id else None

        try:
            yield from self._stream_once(messages, temp, tp, mt, rp, cancel_event)
        except Exception as exc:
            if self.active_gpu_layers > 0 and GPUManager.is_oom_error(exc):
                logger.warning("Runtime GPU inference error (%s); falling back to CPU and retrying.", exc)
                self.device_manager.fallback_controller.record_gpu_failure("llm", exc)
                model_path = self.active_model_path
                with self._lock:
                    self.unload()
                    self._init_backend(
                        Path(model_path),
                        0,
                        self.active_threads,
                        self.active_context_window,
                        min(self.settings.batch_size, 512),
                    )
                    self._set_active_state(
                        Path(model_path),
                        device="cpu",
                        backend="llama.cpp-cpu",
                        gpu_layers=0,
                        threads=self.active_threads,
                        ctx=self.active_context_window,
                        status="cpu_fallback",
                        error=f"Runtime GPU fallback: {exc}",
                    )
                yield from self._stream_once(messages, temp, tp, mt, rp, cancel_event)
            else:
                raise
        finally:
            if stream_id:
                self.cleanup_stream(stream_id)

    @staticmethod
    def _iter_with_repetition_guard(
        token_stream: Iterator[str],
        cancel_event: threading.Event | None,
    ) -> Iterator[str]:
        """Yield tokens incrementally while halting runaway multi-sentence/paragraph loops early."""
        acc_parts: list[str] = []
        acc_len = 0
        tok_count = 0
        for tok in token_stream:
            if cancel_event and cancel_event.is_set():
                break
            if not tok:
                continue
            yield tok
            acc_parts.append(tok)
            acc_len += len(tok)
            tok_count += 1
            if acc_len >= 160 and (tok_count % 12 == 0 or any(ch in tok for ch in "\n.!?\r")):
                if has_repetition_loop("".join(acc_parts)):
                    logger.warning("Detected repetitive generation loop after %d chars; halting stream early.", acc_len)
                    break

    def _stream_once(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: int,
        repeat_penalty: float,
        cancel_event: threading.Event | None,
    ) -> Iterator[str]:
        if self._llm is not None:
            with self._lock:
                stream = self._llm.create_chat_completion(
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=self.settings.presence_penalty,
                    frequency_penalty=self.settings.frequency_penalty,
                    stream=True,
                )

                def _local_tokens() -> Iterator[str]:
                    for chunk in stream:
                        choices = chunk.get("choices", [])
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        tok = delta.get("content")
                        if tok:
                            yield tok

                yield from self._iter_with_repetition_guard(_local_tokens(), cancel_event)
            return

        if self._server_url:
            import json as _json

            payload = {
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "repeat_penalty": repeat_penalty,
                "repeat_last_n": self.settings.repeat_last_n,
                "presence_penalty": self.settings.presence_penalty,
                "frequency_penalty": self.settings.frequency_penalty,
                "stream": True,
            }
            with httpx.stream("POST", f"{self._server_url}/v1/chat/completions", json=payload, timeout=180.0) as resp:
                resp.raise_for_status()

                def _server_tokens() -> Iterator[str]:
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        data = _json.loads(data_str)
                        delta = data.get("choices", [{}])[0].get("delta", {})
                        tok = delta.get("content")
                        if tok:
                            yield tok

                yield from self._iter_with_repetition_guard(_server_tokens(), cancel_event)
            return

        raise RuntimeError("No active llama.cpp backend initialized.")

