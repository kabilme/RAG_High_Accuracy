"""End-to-end FastAPI TestClient integration tests across all API routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import AppSettings
from backend.app.main import create_app


def test_api_end_to_end_lifecycle(isolated_settings: AppSettings, sample_files: dict[str, Path]) -> None:
    app = create_app(app_settings=isolated_settings, load_models_on_startup=False)
    with TestClient(app) as client:
        # 1. Health & Hardware status
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["sqlite"] == "ok"

        r_hw = client.get("/api/hardware/status")
        assert r_hw.status_code == 200
        assert r_hw.json()["snapshot"]["cpu_model"]

        # 2. Switch execution mode to cpu_only safely and back to auto
        r_mode = client.post("/api/hardware/mode", json={"execution_mode": "cpu_only", "restart_services": False})
        assert r_mode.status_code == 200
        assert r_mode.json()["execution_mode"] == "cpu_only"

        r_mode_auto = client.post("/api/hardware/mode", json={"execution_mode": "auto", "restart_services": False})
        assert r_mode_auto.status_code == 200
        assert r_mode_auto.json()["execution_mode"] == "auto"

        # 3. Upload document synchronously
        with sample_files["pdf"].open("rb") as f:
            r_up = client.post(
                "/api/documents/upload?sync=true",
                files={"files": ("Employee_Handbook.pdf", f, "application/pdf")},
            )
        assert r_up.status_code == 200
        assert r_up.json()["uploaded"][0]["job"]["status"] == "completed"
        doc_id = r_up.json()["uploaded"][0]["document"]["document_id"]

        # 4. Preview & Download original file
        r_prev = client.get(f"/api/documents/{doc_id}/preview?page=1")
        assert r_prev.status_code == 200
        assert r_prev.json()["preview"]["selected_page"] == 1

        r_file = client.get(f"/api/documents/{doc_id}/file")
        assert r_file.status_code == 200
        assert r_file.content.startswith(b"%PDF")

        # 5. Settings validation (reject overlap >= chunk_size)
        r_bad_set = client.put("/api/settings", json={"chunk_size_tokens": 200, "chunk_overlap_tokens": 250})
        assert r_bad_set.status_code == 422

        # 6. Chat insufficient evidence query (doesn't require GGUF LLM to safely refuse!)
        r_chat = client.post(
            "/api/chat/ask",
            json={"query": "What is the top-secret Mars launch code PROJ-9999?", "stream": False},
        )
        assert r_chat.status_code == 200
        msg = r_chat.json()["message"]
        assert "could not find sufficient supporting information" in msg["content"].lower()

        # 7. Delete document & verify clean removal
        r_del = client.delete(f"/api/documents/{doc_id}")
        assert r_del.status_code == 200
        r_list = client.get("/api/documents")
        assert r_list.json()["documents"] == []
