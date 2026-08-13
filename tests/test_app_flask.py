"""Tests d'intégration de l'application Flask : upload, dashboard, pipeline.

Utilisent le test_client de Flask (pas de serveur réel démarré), mais
exercent le vrai code de app_flask.py, y compris la création de la base
SQLite du dataset et l'appel au pipeline multi-agents (via MCP).
"""

from __future__ import annotations

import io

import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-secret-key")

    import app_flask

    # Isole les fichiers de test du vrai dossier uploads/ du projet.
    app_flask.UPLOAD_DIR = tmp_path / "uploads"
    app_flask.CLEANED_DATA_DIR = tmp_path / "cleaned_data"
    app_flask.DATASETS_DIR = tmp_path / "dataset_databases"
    for directory in (app_flask.UPLOAD_DIR, app_flask.CLEANED_DATA_DIR, app_flask.DATASETS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    app_flask.app.config.update(TESTING=True)

    with app_flask.app.test_client() as test_client:
        yield test_client


def _sample_csv_bytes() -> bytes:
    rows = ["date,region,revenue,quantity"]
    for i in range(40):
        rows.append(f"2025-01-{(i % 28) + 1:02d},Nord,{100 + i * 5},{5 + i % 4}")
    return "\n".join(rows).encode("utf-8")


def test_dashboard_loads_with_no_dataset(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Aucun dataset actif".encode("utf-8") in response.data


def test_upload_dataset_then_dashboard_shows_metrics(client):
    data = {
        "action": "upload_dataset",
        "dataset_file": (io.BytesIO(_sample_csv_bytes()), "ventes.csv"),
    }
    response = client.post("/", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200
    assert "importé avec succès".encode("utf-8") in response.data


def test_upload_rejects_invalid_extension(client):
    data = {
        "action": "upload_dataset",
        "dataset_file": (io.BytesIO(b"not a real file"), "malware.exe"),
    }
    response = client.post("/", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200
    assert "Format invalide".encode("utf-8") in response.data


@pytest.mark.integration
def test_multi_agent_pipeline_runs_without_crashing_the_app(client):
    """Le pipeline multi-agents (MCP) doit s'exécuter sans faire planter l'app,
    même si Ollama n'est pas disponible dans l'environnement de test."""
    upload_data = {
        "action": "upload_dataset",
        "dataset_file": (io.BytesIO(_sample_csv_bytes()), "ventes.csv"),
    }
    client.post("/", data=upload_data, content_type="multipart/form-data", follow_redirects=True)

    response = client.post(
        "/",
        data={"action": "generate_multi_agent_report"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    # Les résultats des agents MCP (non-LLM) doivent apparaître même si les
    # étapes LLM (Ollama) échouent gracieusement dans cet environnement.
    assert "Pipeline Multi-Agents".encode("utf-8") in response.data


def test_download_pdf_reuses_cached_ai_report_instead_of_recalling_llm(client, monkeypatch):
    """Régression : le téléchargement PDF appelait auparavant generate_report()
    une seconde fois, indépendamment du rapport déjà affiché à l'écran (appel
    LLM redondant, source du blocage signalé sur le dashboard)."""
    import app_flask

    call_count = {"n": 0}

    def fake_generate_report(**kwargs):
        call_count["n"] += 1
        return "Rapport généré artificiellement pour le test."

    monkeypatch.setattr(app_flask, "generate_report", fake_generate_report)

    upload_data = {
        "action": "upload_dataset",
        "dataset_file": (io.BytesIO(_sample_csv_bytes()), "ventes.csv"),
    }
    client.post("/", data=upload_data, content_type="multipart/form-data", follow_redirects=True)

    # 1er appel LLM : génération du rapport affiché sur le dashboard
    client.post("/", data={"action": "generate_ai_report"}, follow_redirects=True)
    assert call_count["n"] == 1

    # Le téléchargement PDF ne doit PAS déclencher un second appel LLM
    pdf_response = client.post("/download/ai-report", follow_redirects=True)
    assert pdf_response.status_code == 200
    assert call_count["n"] == 1, "generate_report() a été rappelé alors que le rapport était déjà en cache"
