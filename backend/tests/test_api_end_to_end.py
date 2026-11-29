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


def test_embed_endpoints_hide_technical_details(isolated_settings: AppSettings, monkeypatch) -> None:
    app = create_app(app_settings=isolated_settings, load_models_on_startup=False)
    with TestClient(app) as client:
        # 1. Status exposes only online boolean
        r_off = client.get("/api/embed/status")
        assert r_off.status_code == 200
        assert r_off.json() == {"online": False}
        assert r_off.headers.get("access-control-allow-origin") == "*"

        # 2. Offline embed ask returns clean non-technical offline message
        r_ask_off = client.post("/api/embed/ask", json={"query": "Hello?"})
        assert r_ask_off.status_code == 200
        body_off = r_ask_off.json()
        assert body_off["online"] is False
        assert "offline" in body_off["message"]["content"].lower()

        # 3. Online embed ask strips internal citations/technical metadata
        container = client.app.state.container
        monkeypatch.setattr(container.llama_engine, "is_ready", lambda: True)
        from backend.app.database.schemas import CitationReference, MessageRecord, RetrievalInspection
        from backend.app.utils.helpers import utc_now_iso

        def fake_ask(_req):
            return (
                "conv_embed_1",
                MessageRecord(
                    message_id="msg_1",
                    conversation_id="conv_embed_1",
                    role="assistant",
                    content="Our office opens at 9 AM [Source: Guide.pdf, Page: 1, Section: Hours].",
                    created_at=utc_now_iso(),
                    sources=[
                        CitationReference(
                            citation_id=1,
                            citation_reference="[Source: Guide.pdf, Page: 1, Section: Hours]",
                            chunk_id="chk_secret",
                            document_id="doc_secret",
                            filename="Guide.pdf",
                            page_number=1,
                            rerank_score=8.5,
                        )
                    ],
                    inspection=RetrievalInspection(original_query="hours", processed_query="hours"),
                    validation_summary={"model_used": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "total_duration_ms": 120.0},
                ),
            )

        monkeypatch.setattr(container.chat_service, "ask", fake_ask)
        r_on = client.get("/api/embed/status")
        assert r_on.json() == {"online": True}

        r_ask_on = client.post("/api/embed/ask", json={"query": "When do you open?"})
        assert r_ask_on.status_code == 200
        body_on = r_ask_on.json()
        assert body_on["online"] is True
        assert body_on["message"]["content"] == "Our office opens at 9 AM."
        serialized = str(body_on).lower()
        for forbidden in ("qwen", "vulkan", "model_used", "inspection", "validation_summary", "rerank_score", "chunk_id", "guide.pdf"):
            assert forbidden not in serialized

        # 4. Embed widget JS is served with permissive CORS
        r_js = client.get("/embed-widget.js")
        assert r_js.status_code == 200
        assert "embed?" in r_js.text
        assert r_js.headers.get("access-control-allow-origin") == "*"
