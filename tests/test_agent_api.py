"""API web de l'agent autonome : objectif protégé par CSRF, flux SSE, mémoire."""

from __future__ import annotations

import json

import pytest

import web.api as api_module
from agents.agentic.runner import stream_agent_run
from tests.agentic_fakes import FakeSession, ScriptedChatModel
from tests.test_app_flask import _upload, app, client  # noqa: F401 - fixtures


@pytest.fixture(autouse=True)
def scripted_agent(monkeypatch):
    model = ScriptedChatModel()
    monkeypatch.setattr(
        api_module,
        "stream_agent_run",
        lambda **kw: stream_agent_run(**kw, model=model, session_factory=FakeSession),
    )


def _events(response):
    events = []
    for block in response.get_data(as_text=True).split("\n\n"):
        if block.startswith("event: "):
            name, data = block.split("\n", 1)
            events.append((name[7:], json.loads(data[6:])))
    return events


def _run(client, goal):  # noqa: F811
    run_id = client.post("/api/agent/goal", json={"goal": goal}).get_json()["run_id"]
    return _events(client.get(f"/api/agent/stream?run={run_id}"))


def test_agent_requires_dataset_and_goal(client):  # noqa: F811
    assert client.post("/api/agent/goal", json={"goal": "x"}).status_code == 400
    _upload(client)
    assert client.post("/api/agent/goal", json={"goal": "  "}).status_code == 400


def test_agent_stream_runs_and_remembers(client):  # noqa: F811
    _upload(client)
    events = _run(client, "Quelle région performe le mieux ?")
    names = [name for name, _ in events]
    assert names[0] == "session" and names[-1] == "complete"
    assert {"plan", "tool_call", "critique", "final"} <= set(names)
    result = events[-1][1]["result"]
    assert result["final_answer"] and result["turns"] == 1

    _run(client, "Et la deuxième ?")
    history = client.get("/api/agent/history").get_json()["history"]
    assert [turn["goal"] for turn in history] == ["Quelle région performe le mieux ?", "Et la deuxième ?"]

    client.post("/api/agent/reset")
    assert client.get("/api/agent/history").get_json()["history"] == []


def test_agent_run_id_is_single_use(client):  # noqa: F811
    _upload(client)
    run_id = client.post("/api/agent/goal", json={"goal": "Top régions"}).get_json()["run_id"]
    assert client.get(f"/api/agent/stream?run={run_id}").status_code == 200
    assert client.get(f"/api/agent/stream?run={run_id}").status_code == 404
    assert client.get("/api/agent/stream?run=forged").status_code == 404


def test_dashboard_shows_agent_panel(client):  # noqa: F811
    _upload(client)
    page = client.get("/").get_data(as_text=True)
    assert 'id="agent"' in page and "data-agent-form" in page
