"""Résumés déterministes des résultats d'outils (mode dégradé, sans LLM)."""

from __future__ import annotations

from typing import Any

from agents.kpi_analyst_agent import _summarize_kpis
from agents.multi_agent_graph import _format_anomalies, _format_forecast, _fr


def _profile(profile: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"- {_fr(profile.get('row_count', 0), 0)} lignes, {profile.get('column_count', '—')} colonnes.",
            f"- Valeurs manquantes : {_fr(profile.get('missing_percentage') or 0, 1)} %"
            f" ; doublons : {_fr(profile.get('duplicate_count') or 0, 0)}.",
            f"- Valeurs aberrantes (règle 3 IQR) : {_fr(profile.get('outlier_count') or 0, 0)}.",
            f"- Score de qualité : {_fr(profile.get('quality_score') or 0, 1)} / 100.",
        ]
    )


def summarize_tool_result(tool_name: str, result: Any) -> str:
    if not isinstance(result, dict):
        return f"- {tool_name} : {str(result)[:300]}"
    if tool_name == "get_kpis":
        return _summarize_kpis(result)
    if tool_name == "profile_active_dataset":
        return _profile(result)
    if tool_name == "detect_dataset_anomalies":
        return _format_anomalies(result)
    if tool_name == "forecast_dataset_metric":
        return _format_forecast(result)
    return f"- {tool_name} : {str(result)[:300]}"
