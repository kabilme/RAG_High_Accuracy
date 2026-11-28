"""File type, magic-byte, size limit, SHA-256, and path traversal validation."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "doc",
    ".txt": "txt",
    ".md": "markdown",
    ".markdown": "markdown",
    ".csv": "csv",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".html": "html",
    ".htm": "html",
    ".json": "json",
}

ZIP_BASED_FORMATS = {".docx", ".xlsx", ".pptx"}
PDF_MAGIC = b"%PDF"
ZIP_MAGIC = b"PK\x03\x04"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


class FileValidationError(ValueError):
    """Raised when an uploaded file fails validation or safety checks."""


def sanitize_filename(filename: str) -> str:
    """Strip directory components and dangerous characters from a filename."""
    base = os.path.basename(filename.replace("\\", "/")).strip()
    if not base or base in {".", ".."}:
        raise FileValidationError("Invalid filename.")
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base)
    cleaned = cleaned.strip(". ")
    if not cleaned:
        raise FileValidationError("Invalid filename after sanitization.")
    return cleaned[:200]


def safe_resolve_under(base_dir: Path, target_path: Path | str) -> Path:
    """Resolve a path and enforce that it resides strictly under base_dir."""
    base_resolved = base_dir.resolve()
    candidate = Path(target_path)
    if not candidate.is_absolute():
        candidate = base_resolved / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise FileValidationError("Path traversal attempt blocked.") from exc
    return resolved


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def validate_upload_bytes(
    filename: str,
    content: bytes,
    max_size_mb: int = 100,
) -> tuple[str, str, str]:
    """Validate filename, extension, file size, and basic content signature.

    Returns:
        Tuple of (sanitized_filename, normalized_file_type, sha256_hash).
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise FileValidationError(
            f"Unsupported file type '{ext or 'none'}'. Supported formats: {supported_list}"
        )

    if not content:
        raise FileValidationError(f"File '{safe_name}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise FileValidationError(
            f"File '{safe_name}' exceeds maximum upload size of {max_size_mb} MB."
        )

    header = content[:16]
    if ext == ".pdf" and not header.lstrip().startswith(PDF_MAGIC):
        raise FileValidationError(f"File '{safe_name}' does not have a valid PDF header.")

    if ext in ZIP_BASED_FORMATS and not header.startswith(ZIP_MAGIC):
        raise FileValidationError(
            f"File '{safe_name}' is not a valid OpenXML archive for {ext}."
        )

    if ext == ".doc":
        # Legacy .doc can be OLE2 compound binary or RTF/plain-text saved as .doc
        is_ole = header.startswith(OLE_MAGIC)
        is_rtf = header.lstrip().startswith(b"{\\rtf")
        is_text = b"\x00" not in content[:512]
        if not (is_ole or is_rtf or is_text):
            raise FileValidationError(f"File '{safe_name}' is not a recognizable .doc file.")

    # Reject obvious binary payloads masquerading as text-based formats
    if ext in {".txt", ".md", ".markdown", ".csv", ".html", ".htm", ".json"}:
        sample = content[:4096]
        if b"\x00" in sample:
            raise FileValidationError(
                f"Text file '{safe_name}' appears to contain binary null bytes."
            )

    file_hash = compute_sha256_bytes(content)
    return safe_name, SUPPORTED_EXTENSIONS[ext], file_hash

