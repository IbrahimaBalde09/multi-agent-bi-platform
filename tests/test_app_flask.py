"""Tests d'intégration de l'application Flask : pages, API JSON, sécurité.

Utilisent le test_client de Flask (aucun serveur réel), mais exercent le vrai
code : création de la base SQLite du dataset, store d'espace de travail,
pipeline multi-agents via MCP.
"""

from __future__ import annotations

import io
import json

import pytest

from web import create_app


def _sample_csv_bytes() -> bytes:
    rows = ["date,region,revenue,quantity"]
    for i in range(40):
        rows.append(
            f"2025-{(i % 4) + 1:02d}-{(i % 28) + 1:02d},{['Nord', 'Sud'][i % 2]},{100 + i * 5},{5 + i % 4}"
        )
    return "\n".join(rows).encode("utf-8")


@pytest.fixture
def app(tmp_path):
    return create_app(
        {
            "TESTING": True,
            "CSRF_ENABLED": False,
            "UPLOAD_DIR": tmp_path / "uploads",
            "CLEANED_DATA_DIR": tmp_path / "cleaned_data",
            "DATASETS_DIR": tmp_path / "dataset_databases",
            "WORKSPACE_DIR": tmp_path / "workspaces",
        }
    )


@pytest.fixture
def client(app):
    with app.test_client() as test_client:
        yield test_client


def _upload(client):
    return client.post(
        "/",
        data={"action": "upload_dataset", "dataset_file": (io.BytesIO(_sample_csv_bytes()), "ventes.csv")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )


def test_dashboard_loads_with_no_dataset(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Aucun dataset actif" in response.data


def test_upload_dataset_then_dashboard_shows_metrics(client):
    response = _upload(client)
    assert response.status_code == 200
    assert "importé avec succès".encode() in response.data
    assert b"ventes.csv" in response.data
    assert "Score qualité".encode() in response.data


def test_upload_rejects_invalid_extension(client):
    response = client.post(
        "/",
        data={"action": "upload_dataset", "dataset_file": (io.BytesIO(b"x"), "malware.exe")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Format invalide" in response.data


def test_session_cookie_stays_small_with_large_state(client, app):
    """Régression : l'état vivait dans le cookie (plafond ~4 Ko). Un gros
    rapport IA le faisait rejeter par le navigateur, et le dataset était
    perdu. L'état est maintenant côté serveur ; le cookie reste minuscule."""
    _upload(client)
    with client.session_transaction() as session:
        workspace_id = session["workspace_id"]
    path = app.config["WORKSPACE_DIR"] / f"{workspace_id}.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["ai_report"] = "Paragraphe d'analyse très détaillé. " * 400  # ~14 Ko
    path.write_text(json.dumps(state), encoding="utf-8")

    response = client.get("/")
    assert b"ventes.csv" in response.data
    cookie = client.get_cookie("session")
    assert cookie is not None and len(cookie.value) < 600


def test_unknown_action_is_rejected_cleanly(client):
    response = client.post("/", data={"action": "drop_tables"}, follow_redirects=True)
    assert b"Action inconnue" in response.data


def test_download_pdf_reuses_cached_ai_report_instead_of_recalling_llm(client, monkeypatch):
    """Régression : le téléchargement PDF relançait un appel LLM complet."""
    import web.pages

    calls = {"n": 0}

    def fake_generate_report(**_kwargs):
        calls["n"] += 1
        return "# Synthèse\n\nRapport généré pour le test."

    monkeypatch.setattr(web.pages, "generate_report", fake_generate_report)
    _upload(client)

    client.post("/", data={"action": "generate_ai_report"}, follow_redirects=True)
    assert calls["n"] == 1

    pdf = client.post("/download/ai-report")
    assert pdf.status_code == 200
    assert pdf.mimetype == "application/pdf"
    assert calls["n"] == 1


# --------------------------------------------------------------------- API
def test_health_endpoint(client):
    data = client.get("/api/health").get_json()
    assert data["status"] == "ok"
    assert data["llm"]["provider"] in {"ollama", "groq"}
    assert "report_agent" in data["agents"]


def test_api_sql_runs_read_only_query(client):
    _upload(client)
    response = client.post(
        "/api/sql",
        json={"query": 'SELECT "region", SUM("revenue") AS total FROM "dataset" GROUP BY 1 ORDER BY 1'},
    )
    data = response.get_json()
    assert response.status_code == 200, data
    assert data["columns"] == ["region", "total"]
    assert data["row_count"] == 2
    assert data["elapsed_ms"] >= 0


@pytest.mark.parametrize(
    "query",
    ['DELETE FROM "dataset"', 'DROP TABLE "dataset"', 'SELECT * FROM "dataset"; DELETE FROM "dataset"'],
)
def test_api_sql_rejects_writes(client, query):
    _upload(client)
    response = client.post("/api/sql", json={"query": query})
    assert response.status_code == 400
    assert response.get_json()["error"]
    # La table est intacte.
    count = client.post("/api/sql", json={"query": 'SELECT COUNT(*) AS n FROM "dataset"'}).get_json()
    assert count["rows"] == [[40]]


def test_api_sql_without_dataset(client):
    response = client.post("/api/sql", json={"query": "SELECT 1"})
    assert response.status_code == 400
    assert "Importez" in response.get_json()["error"]


def test_api_ask_translates_question_and_keeps_memory(client, monkeypatch):
    import agents.nl_sql_agent

    monkeypatch.setattr(
        agents.nl_sql_agent,
        "invoke_llm",
        lambda _prompt: '```sql\nSELECT "region", COUNT(*) AS n FROM "dataset" GROUP BY "region"\n```',
    )
    _upload(client)
    data = client.post("/api/ask", json={"question": "Combien de lignes par région ?"}).get_json()
    assert data["sql"].startswith("SELECT")
    assert data["row_count"] == 2
    assert data["history_size"] == 1
    assert set(data["timings"]) == {"llm_ms", "sql_ms"}

    assert client.post("/api/ask/reset").get_json() == {"ok": True}


# ---------------------------------------------------------------- sécurité
def test_csrf_blocks_post_without_token(tmp_path):
    app = create_app({"TESTING": True, "WORKSPACE_DIR": tmp_path / "ws"})
    with app.test_client() as client:
        assert client.post("/", data={"action": "reset_nl_sql"}).status_code == 400
        assert client.post("/api/sql", json={"query": "SELECT 1"}).status_code == 400


def test_csrf_accepts_valid_token(tmp_path):
    app = create_app({"TESTING": True, "WORKSPACE_DIR": tmp_path / "ws"})
    with app.test_client() as client:
        client.get("/")
        with client.session_transaction() as session:
            token = session["_csrf_token"]
        response = client.post("/api/ask/reset", headers={"X-CSRF-Token": token})
        assert response.status_code == 200


def test_security_headers(client):
    response = client.get("/")
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Server-Timing"].startswith("app;dur=")


# ---------------------------------------------------------------- pipeline
@pytest.mark.integration
def test_pipeline_stream_emits_ordered_events(client):
    """Le flux SSE exécute le vrai pipeline (MCP réel). Sans LLM disponible,
    les agents de langage échouent proprement et le flux se termine."""
    _upload(client)
    response = client.get("/api/pipeline/stream")
    assert response.mimetype == "text/event-stream"

    events = []
    for block in response.get_data(as_text=True).split("\n\n"):
        if block.startswith("event: "):
            name, data = block.split("\n", 1)
            events.append((name[7:], json.loads(data[6:])))

    names = [name for name, _ in events]
    assert names[0] == "topology"
    assert names[1] == "session"
    assert names[-1] == "complete"

    done = {payload["agent"] for name, payload in events if name == "done"}
    assert done == {"kpi_agent", "anomaly_agent", "forecast_agent", "kpi_analyst_agent", "report_agent"}

    # report_agent démarre après la fin des trois branches.
    position = {(n, p.get("agent")): i for i, (n, p) in enumerate(events)}
    for branch in ("kpi_analyst_agent", "anomaly_agent", "forecast_agent"):
        assert position[("done", branch)] < position[("start", "report_agent")]

    complete = events[-1][1]
    assert complete["mcp_calls"] == 4  # kpis, anomalies, prévision, profil : une seule session
    assert complete["result"]["kpis"]["overview"]["row_count"] == 40

    # Le résultat est persisté et réaffiché au rechargement.
    assert b"Rapport multi-agents" in client.get("/").data


@pytest.mark.integration
def test_pipeline_form_fallback_without_javascript(client):
    _upload(client)
    response = client.post("/", data={"action": "generate_multi_agent_report"}, follow_redirects=True)
    assert response.status_code == 200
    assert b"Rapport multi-agents" in response.data


def test_pdf_is_available_even_when_llm_is_down(client, monkeypatch):
    import web.pages
    from utils.llm_provider import LLMUnavailableError

    def down(**_kwargs):
        raise LLMUnavailableError("Ollama ne répond pas.")

    monkeypatch.setattr(web.pages, "generate_report", down)
    _upload(client)
    response = client.post("/download/ai-report")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
