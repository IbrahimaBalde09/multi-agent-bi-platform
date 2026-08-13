"""Pipeline multi-agents (LangGraph) de la plateforme BI.

Architecture : LangGraph orchestre la séquence de raisonnement des agents ;
chaque agent qui a besoin de données sur le dataset actif les obtient en
appelant un outil du serveur MCP (mcp_server.server) via mcp_server.client,
plutôt qu'en import direct de fonctions. C'est ce découplage outils/raisonnement
qui rend l'architecture réellement "Multi-Agents basée sur MCP" — et pas
seulement un jeu de fonctions Python appelées séquentiellement.

Agents du pipeline :
    1. kpi_agent          -> outil MCP get_kpis
    2. kpi_analyst_agent   -> LLM local (Ollama), analyse les KPI obtenus
    3. anomaly_agent       -> outil MCP detect_dataset_anomalies
    4. forecast_agent      -> outil MCP forecast_dataset_metric
    5. report_agent        -> LLM local (Ollama), synthèse exécutive finale
"""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.kpi_analyst_agent import analyze_kpis
from agents.report_agent import generate_report
from mcp_server.client import MCPBIClient, MCPToolError


class BIState(TypedDict):
    database_path: str
    table_name: str
    dataset_name: str
    kpis: Optional[dict[str, Any]]
    kpi_analysis: Optional[str]
    anomalies: Optional[dict[str, Any]]
    forecast: Optional[dict[str, Any]]
    final_report: Optional[str]
    errors: list[str]


def _record_error(state: BIState, step: str, exception: Exception) -> str:
    message = f"[{step}] {exception}"
    state.setdefault("errors", []).append(message)
    return message


def kpi_node(state: BIState) -> dict:
    """Agent 1 : récupère les KPI génériques du dataset actif via l'outil MCP get_kpis."""
    try:
        kpis = MCPBIClient.get_kpis(
            database_path=state["database_path"],
            table_name=state["table_name"],
        )
        return {"kpis": kpis}
    except MCPToolError as exception:
        _record_error(state, "kpi_agent", exception)
        return {"kpis": None}


def kpi_analysis_node(state: BIState) -> dict:
    """Agent 2 : un LLM local interprète les KPI et formule une analyse métier."""
    if not state.get("kpis"):
        return {"kpi_analysis": "KPI indisponibles, analyse ignorée."}

    try:
        analysis = analyze_kpis(state["kpis"])
        return {"kpi_analysis": analysis}
    except Exception as exception:  # noqa: BLE001
        _record_error(state, "kpi_analyst_agent", exception)
        return {"kpi_analysis": "Analyse indisponible (erreur du modèle local)."}


def anomaly_node(state: BIState) -> dict:
    """Agent 3 : détecte les lignes anormales via l'outil MCP detect_dataset_anomalies."""
    try:
        anomalies = MCPBIClient.detect_anomalies(
            database_path=state["database_path"],
            table_name=state["table_name"],
        )
        return {"anomalies": anomalies}
    except MCPToolError as exception:
        _record_error(state, "anomaly_agent", exception)
        return {"anomalies": None}


def forecast_node(state: BIState) -> dict:
    """Agent 4 : prévoit la prochaine période via l'outil MCP forecast_dataset_metric."""
    try:
        forecast = MCPBIClient.forecast_metric(
            database_path=state["database_path"],
            table_name=state["table_name"],
        )
        return {"forecast": forecast}
    except MCPToolError as exception:
        _record_error(state, "forecast_agent", exception)
        return {"forecast": None}


def _format_anomalies(anomalies: dict[str, Any] | None) -> str:
    if not anomalies:
        return "Détection d'anomalies indisponible."
    if not anomalies.get("applicable"):
        return anomalies.get("reason", "Non applicable sur ce dataset.")
    return (
        f"{anomalies['anomaly_count']} ligne(s) anormale(s) détectée(s) "
        f"({anomalies['anomaly_percentage']} % du dataset), sur la base des "
        f"colonnes {', '.join(anomalies['features_used'])}."
    )


def _format_forecast(forecast: dict[str, Any] | None) -> str:
    if not forecast:
        return "Prévision indisponible."
    if not forecast.get("applicable"):
        return forecast.get("reason", "Non applicable sur ce dataset.")
    return (
        f"Tendance à la {forecast['trend']} pour « {forecast['metric']} » : "
        f"prochaine période estimée à {forecast['prediction']:,}"
        .replace(",", " ")
    )


def report_node(state: BIState) -> dict:
    """Agent 5 : un LLM local rédige la synthèse exécutive finale du pipeline."""
    kpis = state.get("kpis") or {}

    try:
        profile = MCPBIClient.profile_dataset(
            database_path=state["database_path"],
            table_name=state["table_name"],
        )
    except MCPToolError as exception:
        _record_error(state, "report_agent.profile", exception)
        profile = None

    try:
        base_report = generate_report(
            summary=kpis.get("overview", {}),
            profile=profile,
            kpis=kpis,
            dataset_name=state.get("dataset_name", "dataset"),
        )
    except Exception as exception:  # noqa: BLE001
        _record_error(state, "report_agent", exception)
        base_report = "Rapport exécutif indisponible (erreur du modèle local)."

    final_report = f"""# Rapport Multi-Agents BI — {state.get("dataset_name", "dataset")}

## 1. Analyse des KPI (agent kpi_analyst)
{state.get("kpi_analysis") or "Non disponible."}

## 2. Détection d'anomalies (agent anomaly, via outil MCP)
{_format_anomalies(state.get("anomalies"))}

## 3. Prévision (agent forecast, via outil MCP)
{_format_forecast(state.get("forecast"))}

## 4. Synthèse exécutive (agent report)
{base_report}
"""

    if state.get("errors"):
        final_report += "\n---\n_Avertissements pipeline :_\n" + "\n".join(
            f"- {error}" for error in state["errors"]
        )

    return {"final_report": final_report}


def build_bi_graph():
    graph = StateGraph(BIState)

    graph.add_node("kpi_agent", kpi_node)
    graph.add_node("kpi_analyst_agent", kpi_analysis_node)
    graph.add_node("anomaly_agent", anomaly_node)
    graph.add_node("forecast_agent", forecast_node)
    graph.add_node("report_agent", report_node)

    graph.add_edge(START, "kpi_agent")
    graph.add_edge("kpi_agent", "kpi_analyst_agent")
    graph.add_edge("kpi_analyst_agent", "anomaly_agent")
    graph.add_edge("anomaly_agent", "forecast_agent")
    graph.add_edge("forecast_agent", "report_agent")
    graph.add_edge("report_agent", END)

    return graph.compile()


def run_multi_agent_analysis(
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
) -> BIState:
    """Exécute le pipeline complet et retourne l'état final (rapport inclus).

    Utilisé par agents.orchestrator.run_pipeline, point d'entrée appelé
    depuis l'application Flask.
    """
    app = build_bi_graph()

    result = app.invoke(
        {
            "database_path": database_path,
            "table_name": table_name,
            "dataset_name": dataset_name,
            "kpis": None,
            "kpi_analysis": None,
            "anomalies": None,
            "forecast": None,
            "final_report": None,
            "errors": [],
        }
    )

    return result
