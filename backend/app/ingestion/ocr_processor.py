"""Optional CPU-based OCR processor for scanned PDF pages using RapidOCR."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class OCRPageResult:
    page_number: int
    text: str
    confidence: float | None
    success: bool
    error: str | None = None


class OCRProcessor:
    """Performs page-by-page CPU OCR on rendered page images when selectable text is missing."""

    def __init__(self) -> None:
        self._engine = None
        self._init_error: str | None = None
        self._lock = threading.Lock()

    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            try:
                from rapidocr import EngineType, RapidOCR

                try:
                    self._engine = RapidOCR()
                except Exception as ort_exc:
                    if "onnxruntime" in str(ort_exc).lower():
                        logger.warning(
                            "RapidOCR ONNXRuntime unavailable (%s); falling back to RapidOCR PyTorch backend.",
                            ort_exc,
                        )
                        self._engine = RapidOCR(
                            params={
                                "Det.engine_type": EngineType.TORCH,
                                "Cls.engine_type": EngineType.TORCH,
                                "Rec.engine_type": EngineType.TORCH,
                            }
                        )
                    else:
                        raise
                return self._engine
            except Exception as exc:
                self._init_error = str(exc)
                logger.warning("RapidOCR initialization failed: %s", exc)
                return None

    def ocr_image_bytes(self, image_bytes: bytes, page_number: int) -> OCRPageResult:
        """Run CPU OCR on PNG/JPEG bytes for a single page."""
        engine = self._get_engine()
        if engine is None:
            return OCRPageResult(
                page_number=page_number,
                text="",
                confidence=None,
                success=False,
                error=f"OCR engine unavailable: {self._init_error or 'not installed'}",
            )

        try:
            import io
            import numpy as np
            from PIL import Image

            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            arr = np.array(img)
            result = engine(arr)

            lines: list[str] = []
            scores: list[float] = []

            # RapidOCR 3.x returns RapidOCROutput with .txts and .scores; 1.x returns (list, elapse)
            if hasattr(result, "txts") and result.txts:
                txts = list(result.txts)
                raw_scores = list(result.scores) if getattr(result, "scores", None) is not None else []
                for idx, txt in enumerate(txts):
                    if txt and str(txt).strip():
                        lines.append(str(txt).strip())
                        if idx < len(raw_scores) and raw_scores[idx] is not None:
                            scores.append(float(raw_scores[idx]))
            elif isinstance(result, tuple) and result[0]:
                for item in result[0]:
                    if len(item) >= 2 and item[1]:
                        lines.append(str(item[1]).strip())
                        if len(item) >= 3 and item[2] is not None:
                            scores.append(float(item[2]))

            text = "\n".join(lines).strip()
            avg_conf = round(sum(scores) / len(scores), 4) if scores else None
            if not text:
                return OCRPageResult(
                    page_number=page_number,
                    text="",
                    confidence=avg_conf,
                    success=False,
                    error="No text recognized on scanned page.",
                )
            return OCRPageResult(
                page_number=page_number,
                text=text,
                confidence=avg_conf,
                success=True,
            )
        except Exception as exc:
            logger.warning("OCR failed on page %d: %s", page_number, exc)
            return OCRPageResult(
                page_number=page_number,
                text="",
                confidence=None,
                success=False,
                error=str(exc),
            )

