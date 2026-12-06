"""Tests du graphe LangGraph, avec une fausse session MCP (aucun sous-processus).

Vérifient la topologie (parallélisme, jointure), le reducer d'erreurs et
l'instrumentation, indépendamment du serveur MCP et du LLM.
"""

from __future__ import annotations

import threading
import time

import pytest

import agents.multi_agent_graph as graph_module
from mcp_server.client import MCPToolError


class FakeSession:
    """Imite MCPSession ; chaque outil dort 0,2 s pour rendre le parallélisme mesurable."""

    def __init__(self, fail: set[str] | None = None):
        self.fail = fail or set()
        self.threads: set[int] = set()
        self.call_count = 0
        self._lock = threading.Lock()

    def _call(self, name, value):
        with self._lock:
            self.threads.add(threading.get_ident())
            self.call_count += 1
        time.sleep(0.2)
        if name in self.fail:
            raise MCPToolError(f"{name} en panne")
        return value

    def get_kpis(self, *_):
        return self._call("get_kpis", {"overview": {"row_count": 10}})

    def detect_anomalies(self, *_):
        return self._call(
            "anomalies",
            {"applicable": True, "anomaly_count": 1, "anomaly_percentage": 10.0, "features_used": ["a", "b"]},
        )

    def forecast_metric(self, *_):
        return self._call(
            "forecast", {"applicable": True, "trend": "hausse", "metric": "ca", "prediction": 1234.5}
        )

    def profile_dataset(self, *_):
        return self._call("profile", {"row_count": 10})

    def start(self):
        return self

    def close(self):
        pass


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(graph_module, "analyze_kpis", lambda kpis: "Analyse fictive.")
    monkeypatch.setattr(graph_module, "generate_report", lambda **_: "Synthèse fictive.")


def test_data_agents_run_in_parallel():
    session = FakeSession()
    started = time.perf_counter()
    state = graph_module.run_multi_agent_analysis("db", session=session)
    elapsed = time.perf_counter() - started

    # Séquentiel : 4 x 0,2 s = 0,8 s. Les 3 agents de données en parallèle,
    # puis le profil du rapport : environ 0,4 s.
    assert elapsed < 0.65, f"pipeline séquentiel ? {elapsed:.2f} s"
    assert len(session.threads) >= 2
    assert set(state["timings"]) == {
        "kpi_agent",
        "anomaly_agent",
        "forecast_agent",
        "kpi_analyst_agent",
        "report_agent",
    }
    assert "Synthèse fictive." in state["final_report"]
    assert "1\u202f234,50" in state["final_report"]
    assert "(10,0 % du jeu)" in state["final_report"]
    assert state["errors"] == []


def test_errors_from_parallel_branches_are_all_kept():
    """Le reducer operator.add conserve les erreurs écrites en parallèle."""
    session = FakeSession(fail={"anomalies", "forecast"})
    state = graph_module.run_multi_agent_analysis("db", session=session)

    assert len(state["errors"]) == 2
    assert any("anomaly_agent" in e for e in state["errors"])
    assert any("forecast_agent" in e for e in state["errors"])
    assert "Avertissements du pipeline" in state["final_report"]
    assert state["kpi_analysis"] == "Analyse fictive."


def test_llm_failure_degrades_gracefully(monkeypatch):
    def boom(_kpis):
        raise RuntimeError("LLM injoignable")

    monkeypatch.setattr(graph_module, "analyze_kpis", boom)
    state = graph_module.run_multi_agent_analysis("db", session=FakeSession())
    assert "Analyse indisponible" in state["kpi_analysis"]
    assert any("LLM injoignable" in e for e in state["errors"])
    assert state["final_report"]


def test_stream_emits_start_before_done_and_join_last(monkeypatch):
    monkeypatch.setattr(graph_module, "MCPSession", FakeSession)
    events = list(graph_module.stream_multi_agent_analysis("db"))

    kinds = [(e["type"], e.get("agent")) for e in events]
    assert kinds[0] == ("session", None)
    assert kinds[-1] == ("complete", None)
    for agent in ("kpi_agent", "anomaly_agent", "forecast_agent", "kpi_analyst_agent", "report_agent"):
        assert kinds.index(("start", agent)) < kinds.index(("done", agent))
    assert kinds.index(("start", "report_agent")) > max(
        kinds.index(("done", a)) for a in ("kpi_analyst_agent", "anomaly_agent", "forecast_agent")
    )
    assert events[-1]["mcp_calls"] == 4
