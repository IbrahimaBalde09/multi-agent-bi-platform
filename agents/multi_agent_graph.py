"""Pipeline multi-agents (LangGraph) de la plateforme BI.

Topologie (DAG, exécution parallèle par LangGraph) ::

            ┌──────────── kpi_agent ──── kpi_analyst_agent ─┐
    START ──┼──────────── anomaly_agent ────────────────────┼── report_agent ── END
            └──────────── forecast_agent ───────────────────┘

* Les trois agents de données démarrent **simultanément** : ils sont
  indépendants et interrogent le serveur MCP via une **session unique et
  partagée** (``MCPSession``), transmise par la configuration LangGraph.
* ``kpi_analyst_agent`` (LLM) démarre dès que les KPI sont disponibles,
  sans attendre la détection d'anomalies ni la prévision.
* ``report_agent`` est un nœud de jointure : LangGraph ne le déclenche
  qu'une fois ses trois prédécesseurs terminés.

Chaque nœud est instrumenté : il émet un événement ``start`` sur le canal
``custom`` du stream LangGraph et enregistre sa durée dans ``timings``.
Les erreurs passent par un *reducer* (``operator.add``) plutôt que par une
mutation de l'état, ce qui reste correct quand plusieurs nœuds écrivent en
parallèle.
"""

from __future__ import annotations

import contextlib
import operator
import time
from collections.abc import Callable, Iterator
from functools import wraps
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from agents.kpi_analyst_agent import analyze_kpis
from agents.report_agent import generate_report
from mcp_server.client import MCPSession, MCPToolError

AGENTS: list[dict[str, str]] = [
    {"id": "kpi_agent", "label": "KPI", "kind": "mcp", "tool": "get_kpis"},
    {"id": "anomaly_agent", "label": "Anomalies", "kind": "mcp", "tool": "detect_dataset_anomalies"},
    {"id": "forecast_agent", "label": "Prévision", "kind": "mcp", "tool": "forecast_dataset_metric"},
    {"id": "kpi_analyst_agent", "label": "Analyste KPI", "kind": "llm", "tool": "LLM"},
    {"id": "report_agent", "label": "Rapport", "kind": "llm", "tool": "LLM + profile_active_dataset"},
]

EDGES: list[tuple[str, str]] = [
    ("kpi_agent", "kpi_analyst_agent"),
    ("kpi_analyst_agent", "report_agent"),
    ("anomaly_agent", "report_agent"),
    ("forecast_agent", "report_agent"),
]


def _merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


class BIState(TypedDict, total=False):
    database_path: str
    table_name: str
    dataset_name: str
    kpis: dict[str, Any] | None
    kpi_analysis: str | None
    anomalies: dict[str, Any] | None
    forecast: dict[str, Any] | None
    final_report: str | None
    errors: Annotated[list[str], operator.add]
    timings: Annotated[dict[str, float], _merge_dicts]


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------
def _emit(event: dict[str, Any]) -> None:
    # Hors stream (invoke), il n'y a pas d'écrivain : l'émission est optionnelle.
    with contextlib.suppress(Exception):
        get_stream_writer()(event)


def instrumented(agent_id: str) -> Callable:
    """Décore un nœud : émet ``start``, mesure la durée, capture les erreurs."""

    def decorator(node: Callable[[BIState, RunnableConfig], dict]) -> Callable:
        @wraps(node)
        def wrapper(state: BIState, config: RunnableConfig) -> dict:
            _emit({"type": "start", "agent": agent_id, "ts": time.time()})
            started = time.perf_counter()
            update = node(state, config)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            update = dict(update)
            update["timings"] = {agent_id: elapsed_ms}
            return update

        return wrapper

    return decorator


def _mcp(config: RunnableConfig) -> MCPSession:
    session = (config.get("configurable") or {}).get("mcp")
    if session is None:
        raise MCPToolError("Aucune session MCP fournie au pipeline.")
    return session


def _error(step: str, exception: Exception) -> list[str]:
    return [f"[{step}] {exception}"]


# ---------------------------------------------------------------------------
# Nœuds (agents)
# ---------------------------------------------------------------------------
@instrumented("kpi_agent")
def kpi_node(state: BIState, config: RunnableConfig) -> dict:
    """Agent de données : KPI génériques via l'outil MCP get_kpis."""
    try:
        return {"kpis": _mcp(config).get_kpis(state["database_path"], state["table_name"])}
    except MCPToolError as exception:
        return {"kpis": None, "errors": _error("kpi_agent", exception)}


@instrumented("kpi_analyst_agent")
def kpi_analysis_node(state: BIState, config: RunnableConfig) -> dict:
    """Agent LLM : interprète les KPI en langage métier."""
    if not state.get("kpis"):
        return {"kpi_analysis": "KPI indisponibles, analyse ignorée."}
    try:
        return {"kpi_analysis": analyze_kpis(state["kpis"])}
    except Exception as exception:  # noqa: BLE001
        return {
            "kpi_analysis": "Analyse indisponible : le modèle de langage n'a pas répondu.",
            "errors": _error("kpi_analyst_agent", exception),
        }


@instrumented("anomaly_agent")
def anomaly_node(state: BIState, config: RunnableConfig) -> dict:
    """Agent de données : Isolation Forest via l'outil MCP detect_dataset_anomalies."""
    try:
        return {"anomalies": _mcp(config).detect_anomalies(state["database_path"], state["table_name"])}
    except MCPToolError as exception:
        return {"anomalies": None, "errors": _error("anomaly_agent", exception)}


@instrumented("forecast_agent")
def forecast_node(state: BIState, config: RunnableConfig) -> dict:
    """Agent de données : tendance et prévision via l'outil MCP forecast_dataset_metric."""
    try:
        return {"forecast": _mcp(config).forecast_metric(state["database_path"], state["table_name"])}
    except MCPToolError as exception:
        return {"forecast": None, "errors": _error("forecast_agent", exception)}


def _fr(number: float, decimals: int = 2) -> str:
    """1234567.891 -> « 1 234 567,89 » (espace fine insécable, virgule)."""
    if number is None:
        return "—"
    text = f"{float(number):,.{decimals}f}".replace(",", "\u202f").replace(".", ",")
    return text.removesuffix(",00") if decimals == 2 else text


def _format_anomalies(anomalies: dict[str, Any] | None) -> str:
    if not anomalies:
        return "Détection d'anomalies indisponible."
    if not anomalies.get("applicable"):
        return anomalies.get("reason", "Non applicable sur ce dataset.")
    count = anomalies["anomaly_count"]
    columns = len(anomalies.get("features_used", []))
    if count == 0:
        return (
            f"Aucune ligne ne s'écarte nettement du reste sur les {columns} colonnes numériques "
            "analysées. Les valeurs hautes ou basses restent dans la dispersion normale du jeu."
        )
    lines = [
        f"**{_fr(count, 0)} ligne{'s' if count > 1 else ''}** "
        f"({_fr(anomalies['anomaly_percentage'], 1)} % du jeu) s'écarte{'nt' if count > 1 else ''} "
        f"nettement du reste, sur {columns} colonnes numériques analysées."
    ]
    by_column = anomalies.get("by_column") or {}
    if by_column:
        top = ", ".join(f"{column} ({n})" for column, n in list(by_column.items())[:4])
        lines.append(f"\nValeurs extrêmes les plus fréquentes : {top}.")
    examples = [a for a in anomalies.get("anomalies", []) if a.get("reasons")][:5]
    if examples:
        lines.append("\nLes plus atypiques :\n")
        for anomaly in examples:
            parts = [
                f"{r['column']} = {_fr(r['value'], 2)} (médiane {_fr(r['median'], 2)})"
                for r in anomaly["reasons"][:2]
            ]
            lines.append(f"- Ligne {anomaly['row']} : " + " ; ".join(parts))
    return "\n".join(lines)


def _format_forecast(forecast: dict[str, Any] | None) -> str:
    if not forecast:
        return "Prévision indisponible."
    if not forecast.get("applicable"):
        return forecast.get("reason", "Non applicable sur ce dataset.")
    basis = {"somme": "total mensuel", "moyenne": "moyenne mensuelle"}.get(forecast.get("aggregation"))
    periods = forecast.get("periods_used")
    detail = ", ".join(x for x in (basis, f"{periods} mois" if periods else None) if x)
    text = (
        f"Tendance à la {forecast['trend']} pour « {forecast['metric']} »"
        f"{f' ({detail})' if detail else ''} : prochain mois estimé à {_fr(forecast['prediction'])}."
    )
    excluded = forecast.get("excluded_partial_periods") or []
    if excluded:
        text += f" Mois incomplets écartés du calcul : {', '.join(excluded)}."
    return text


@instrumented("report_agent")
def report_node(state: BIState, config: RunnableConfig) -> dict:
    """Agent LLM de jointure : synthèse exécutive à partir de tous les résultats."""
    kpis = state.get("kpis") or {}
    errors: list[str] = []

    try:
        profile = _mcp(config).profile_dataset(state["database_path"], state["table_name"])
    except MCPToolError as exception:
        errors += _error("report_agent.profile", exception)
        profile = None

    try:
        base_report = generate_report(
            summary=kpis.get("overview", {}),
            profile=profile,
            kpis=kpis,
            dataset_name=state.get("dataset_name", "dataset"),
        )
    except Exception as exception:  # noqa: BLE001
        errors += _error("report_agent", exception)
        base_report = "Synthèse indisponible : le modèle de langage n'a pas répondu."

    final_report = f"""# Rapport multi-agents — {state.get("dataset_name", "dataset")}

## Analyse des KPI
{state.get("kpi_analysis") or "Non disponible."}

## Détection d'anomalies
{_format_anomalies(state.get("anomalies"))}

## Prévision
{_format_forecast(state.get("forecast"))}

## Synthèse exécutive
{base_report}
"""
    all_errors = (state.get("errors") or []) + errors
    if all_errors:
        final_report += "\n---\n\n**Avertissements du pipeline**\n\n" + "\n".join(
            f"- {error}" for error in all_errors
        )

    return {"final_report": final_report, "errors": errors}


# ---------------------------------------------------------------------------
# Construction et exécution
# ---------------------------------------------------------------------------
_NODES: dict[str, Callable] = {
    "kpi_agent": kpi_node,
    "kpi_analyst_agent": kpi_analysis_node,
    "anomaly_agent": anomaly_node,
    "forecast_agent": forecast_node,
    "report_agent": report_node,
}


def build_bi_graph():
    graph = StateGraph(BIState)
    for name, node in _NODES.items():
        graph.add_node(name, node)

    for entry in ("kpi_agent", "anomaly_agent", "forecast_agent"):
        graph.add_edge(START, entry)
    graph.add_edge("kpi_agent", "kpi_analyst_agent")
    # Jointure : report_agent attend la fin de ses trois prédécesseurs.
    graph.add_edge(["kpi_analyst_agent", "anomaly_agent", "forecast_agent"], "report_agent")
    graph.add_edge("report_agent", END)
    return graph.compile()


_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_bi_graph()
    return _GRAPH


def _initial_state(database_path: str, table_name: str, dataset_name: str) -> BIState:
    return {
        "database_path": database_path,
        "table_name": table_name,
        "dataset_name": dataset_name,
        "kpis": None,
        "kpi_analysis": None,
        "anomalies": None,
        "forecast": None,
        "final_report": None,
        "errors": [],
        "timings": {},
    }


def run_multi_agent_analysis(
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
    session: MCPSession | None = None,
) -> BIState:
    """Exécute le pipeline complet et retourne l'état final (rapport inclus)."""
    owns_session = session is None
    session = session or MCPSession().start()
    try:
        return get_graph().invoke(
            _initial_state(database_path, table_name, dataset_name),
            config={"configurable": {"mcp": session}},
        )
    finally:
        if owns_session:
            session.close()


def stream_multi_agent_analysis(
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
) -> Iterator[dict[str, Any]]:
    """Exécute le pipeline en émettant un événement par étape.

    Événements produits (dict JSON-sérialisables) :

    * ``{"type": "session", "status": "ready", "startup_ms": ...}``
    * ``{"type": "start", "agent": ...}`` — un agent démarre
    * ``{"type": "done", "agent": ..., "duration_ms": ..., "data": {...}}``
    * ``{"type": "complete", "result": {...}, "total_ms": ...}``
    * ``{"type": "error", "message": ...}``
    """
    started = time.perf_counter()
    try:
        session = MCPSession().start()
    except MCPToolError as exception:
        yield {"type": "error", "message": str(exception)}
        return

    yield {
        "type": "session",
        "status": "ready",
        "startup_ms": round((time.perf_counter() - started) * 1000, 1),
    }

    final: dict[str, Any] = _initial_state(database_path, table_name, dataset_name)
    try:
        for mode, payload in get_graph().stream(
            _initial_state(database_path, table_name, dataset_name),
            config={"configurable": {"mcp": session}},
            stream_mode=["custom", "updates"],
        ):
            if mode == "custom":
                yield payload
                continue
            for agent, update in payload.items():
                update = update or {}
                for key, value in update.items():
                    if key == "errors":
                        final["errors"] = final.get("errors", []) + list(value or [])
                    elif key == "timings":
                        final["timings"] = {**final.get("timings", {}), **(value or {})}
                    else:
                        final[key] = value
                yield {
                    "type": "done",
                    "agent": agent,
                    "duration_ms": (update.get("timings") or {}).get(agent),
                    "errors": update.get("errors") or [],
                    "data": {k: v for k, v in update.items() if k not in {"timings", "errors"}},
                }
    except Exception as exception:  # noqa: BLE001 - remonté au client SSE
        yield {"type": "error", "message": str(exception)}
        return
    finally:
        mcp_calls = session.call_count
        session.close()

    yield {
        "type": "complete",
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
        "mcp_calls": mcp_calls,
        "result": summarize_state(final),
    }


def summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "final_report": state.get("final_report", ""),
        "kpis": state.get("kpis"),
        "kpi_analysis": state.get("kpi_analysis"),
        "anomalies": state.get("anomalies"),
        "forecast": state.get("forecast"),
        "errors": state.get("errors", []),
        "timings": state.get("timings", {}),
    }
