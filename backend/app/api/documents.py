"""Document upload, preview, download, search, re-indexing, and deletion API routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.utils.file_validation import FileValidationError, safe_resolve_under

router = APIRouter(prefix="/api/documents", tags=["documents"], dependencies=[Depends(require_auth)])


@router.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    sync: bool = Query(default=False, description="Process synchronously before returning"),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for f in files:
        fname = f.filename or "unnamed"
        try:
            raw = await f.read()
            doc, job, is_dup = container.document_service.submit_upload(
                filename=fname,
                content=raw,
                background=not sync,
            )
            results.append(
                {
                    "document": doc.model_dump(),
                    "job": job.model_dump(),
                    "duplicate": is_dup,
                }
            )
        except FileValidationError as exc:
            errors.append({"filename": fname, "error": str(exc)})
        except Exception as exc:
            errors.append({"filename": fname, "error": f"Upload failed: {exc}"})

    if not results and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return {"uploaded": results, "errors": errors}


@router.get("")
def list_documents(
    search: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = container.db.list_documents(search=search)
    jobs = container.db.list_jobs(limit=30)
    return {
        "documents": [d.model_dump() for d in docs],
        "jobs": [j.model_dump() for j in jobs],
    }


@router.get("/jobs")
def list_jobs(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {"jobs": [j.model_dump() for j in container.db.list_jobs(limit=50)]}


@router.get("/{document_id}")
def get_document(document_id: str, container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    doc = container.db.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = container.db.get_document_chunks(document_id, include_parents=False)
    return {
        "document": doc.model_dump(),
        "chunks": [c.model_dump() for c in chunks[:200]],
    }


@router.get("/{document_id}/preview")
def preview_document(
    document_id: str,
    page: int | None = Query(default=None, ge=1),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    doc = container.db.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    preview = container.document_service.get_document_preview(document_id)
    if page is not None:
        preview["selected_page"] = page
    return {"document": doc.model_dump(), "preview": preview}


@router.get("/{document_id}/file")
def download_document_file(
    document_id: str,
    container: AppContainer = Depends(get_container),
):
    doc = container.db.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    docs_dir = Path(container.settings.documents_dir)
    try:
        resolved = safe_resolve_under(docs_dir, doc.file_path)
    except FileValidationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not resolved.exists():
        raise HTTPException(status_code=404, detail="Stored document file missing on disk.")
    return FileResponse(
        path=str(resolved),
        filename=doc.filename,
        content_disposition_type="inline",
    )


@router.post("/{document_id}/reindex")
def reindex_document(
    document_id: str,
    sync: bool = Query(default=False),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    try:
        job = container.document_service.reindex_document(document_id, background=not sync)
        return {"job": job.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/reindex-all")
def reindex_all_documents(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    summary = container.document_service.reindex_all()
    return {"status": "completed", **summary}


@router.delete("/{document_id}")
def delete_document(document_id: str, container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    deleted = container.document_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}

