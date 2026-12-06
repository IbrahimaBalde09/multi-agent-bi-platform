"""Doublures de test de la couche agentique : faux modèle de chat et fausse session MCP."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

KPIS = {
    "overview": {"row_count": 60, "column_count": 4, "missing_percentage": 0.0, "duplicate_percentage": 0.0},
    "business_metrics": {"revenue": {"label": "Chiffre d'affaires", "column": "revenue", "value": 15270.0}},
    "numeric_kpis": [
        {"column": "revenue", "sum": 15270.0, "mean": 254.5, "minimum": 100.0, "maximum": 357.0},
    ],
    "categorical_kpis": [{"column": "region", "top_value": "Nord", "top_percentage": 25.0}],
    "date_kpis": [],
}

SPECS = [
    {
        "name": name,
        "description": f"Outil {name}.",
        "input_schema": {
            "type": "object",
            "properties": {"database_path": {"type": "string"}, "table_name": {"type": "string"}, **extra},
            "required": ["database_path", *extra_required],
        },
    }
    for name, extra, extra_required in [
        ("describe_schema", {}, []),
        ("get_kpis", {}, []),
        ("profile_active_dataset", {}, []),
        ("detect_dataset_anomalies", {"contamination": {"type": "number"}}, []),
        ("forecast_dataset_metric", {"metric": {"type": "string"}}, []),
        ("run_readonly_sql", {"query": {"type": "string"}, "max_rows": {"type": "integer"}}, ["query"]),
    ]
]

RESULTS: dict[str, Any] = {
    "describe_schema": {
        "table_name": "dataset",
        "columns": [{"name": "revenue", "type": "REAL"}],
        "row_count": 60,
    },
    "get_kpis": KPIS,
    "profile_active_dataset": {
        "row_count": 60,
        "column_count": 4,
        "missing_percentage": 0.0,
        "duplicate_count": 0,
        "outlier_count": 0,
        "quality_score": 98.5,
    },
    "detect_dataset_anomalies": {
        "applicable": True,
        "anomaly_count": 2,
        "anomaly_percentage": 3.3,
        "features_used": ["revenue", "quantity"],
    },
    "forecast_dataset_metric": {
        "applicable": True,
        "trend": "hausse",
        "metric": "revenue",
        "prediction": 8123.4,
        "aggregation": "somme",
        "periods_used": 2,
    },
    "run_readonly_sql": {
        "columns": ["region", "total"],
        "rows": [["Nord", 4120.0], ["Sud", 3950.0]],
        "row_count": 2,
    },
}


class FakeSession:
    """Imite MCPSession : schémas d'outils + résultats fixes, thread-safe."""

    def __init__(self, delay: float = 0.0, fail: set[str] | None = None):
        self.delay = delay
        self.fail = fail or set()
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.threads: set[int] = set()
        self.closed = False
        self._lock = threading.Lock()

    def list_tool_specs(self):
        return SPECS

    def call_tool(self, name: str, **arguments: Any):
        with self._lock:
            self.calls.append((name, arguments))
            self.threads.add(threading.get_ident())
        time.sleep(self.delay)
        if name in self.fail:
            raise RuntimeError(f"{name} en panne")
        return RESULTS[name]

    def close(self):
        self.closed = True


Script = Callable[[str, list[BaseMessage]], AIMessage]


def role_of(messages: list[BaseMessage]) -> str:
    system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
    if "superviseur" in system:
        return "planner"
    if "rédacteur en chef" in system:
        return "synthesizer"
    if "critique qualité" in system:
        return "critic"
    for agent in ("analyste KPI", "auditeur qualité", "prévisionniste"):
        if agent in system:
            return agent
    return "unknown"


def default_script(role: str, messages: list[BaseMessage]) -> AIMessage:
    """Scénario nominal : plan à 2 agents, 1 appel d'outil chacun, synthèse ancrée, critique OK."""
    if role == "planner":
        plan = {
            "rationale": "Performance et qualité demandées.",
            "steps": [
                {"agent": "analyste_kpi", "task": "Mesurer le chiffre d'affaires par région."},
                {"agent": "auditeur_qualite", "task": "Évaluer la fiabilité des données."},
            ],
        }
        return AIMessage(content=json.dumps(plan, ensure_ascii=False))
    if role in {"analyste KPI", "auditeur qualité", "prévisionniste"}:
        if not any(isinstance(m, ToolMessage) for m in messages):
            tool = {
                "analyste KPI": "run_readonly_sql",
                "auditeur qualité": "detect_dataset_anomalies",
                "prévisionniste": "forecast_dataset_metric",
            }[role]
            args = (
                {"query": 'SELECT region, SUM(revenue) AS total FROM "dataset" GROUP BY region'}
                if tool == "run_readonly_sql"
                else {}
            )
            return AIMessage(
                content="Je consulte les données.",
                tool_calls=[{"name": tool, "args": args, "id": f"c-{role}"}],
            )
        if role == "analyste KPI":
            return AIMessage(content="- Nord mène avec 4 120 de chiffre d'affaires, devant Sud (3 950).")
        if role == "auditeur qualité":
            return AIMessage(content="- 2 lignes anormales (3,3 % du jeu).")
        return AIMessage(content="- Tendance à la hausse, prochain mois estimé à 8 123,4.")
    if role == "synthesizer":
        return AIMessage(
            content="## Réponse\nNord est la première région avec 4 120.\n\n## Constats clés\n"
            "- Sud suit avec 3 950.\n- 2 lignes anormales (3,3 %).\n\n## Recommandations\n- Vérifier les anomalies.\n\n"
            "## Limites\nÉchantillon limité."
        )
    if role == "critic":
        return AIMessage(content='{"approved": true, "issues": []}')
    return AIMessage(content="?")


class ScriptedChatModel:
    """Faux modèle de chat compatible ``bind_tools`` / ``invoke``, thread-safe."""

    def __init__(self, script: Script = default_script):
        self.script = script
        self.calls: list[str] = []
        self.bound_tools: dict[str, list[str]] = {}
        self.tool_choices: list[str] = []
        self._lock = threading.Lock()

    def bind_tools(self, tools, tool_choice: str | None = None):
        model = self
        if tool_choice:
            with self._lock:
                self.tool_choices.append(tool_choice)

        class _Bound:
            def invoke(self, messages):
                return model.invoke(messages)

        with self._lock:
            names = [tool.name for tool in tools]
            self.bound_tools[",".join(sorted(names))] = names
        return _Bound()

    def invoke(self, messages):
        role = role_of(messages)
        with self._lock:
            self.calls.append(role)
        return self.script(role, messages)
