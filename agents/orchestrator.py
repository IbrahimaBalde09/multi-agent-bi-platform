"""Point d'entrée unique du pipeline multi-agents.

Ce module encapsule agents.multi_agent_graph pour offrir une API simple et
stable à l'application Flask (app_flask.py), indépendante des détails
d'implémentation internes du graphe LangGraph.
"""

from __future__ import annotations

from typing import Any

from agents.multi_agent_graph import run_multi_agent_analysis


def run_pipeline(
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
) -> dict[str, Any]:
    """Exécute le pipeline multi-agents complet sur le dataset actif.

    Retourne un dictionnaire contenant à la fois le rapport final assemblé
    et les résultats intermédiaires de chaque agent (KPI, analyse, anomalies,
    prévision), pour permettre à l'interface d'afficher chaque étape.
    """
    state = run_multi_agent_analysis(
        database_path=database_path,
        table_name=table_name,
        dataset_name=dataset_name,
    )

    return {
        "final_report": state.get("final_report", ""),
        "kpis": state.get("kpis"),
        "kpi_analysis": state.get("kpi_analysis"),
        "anomalies": state.get("anomalies"),
        "forecast": state.get("forecast"),
        "errors": state.get("errors", []),
    }
