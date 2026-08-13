"""Agent d'analyse des KPI (raisonnement LLM local via Ollama).

Contrairement à l'ancienne version (voir legacy/agents/multi_agent_graph.py
pour l'usage original), cet agent consomme le format générique produit par
agents.kpi_agent.calculate_dynamic_kpis — celui réellement utilisé par
l'application Flask et par l'outil MCP get_kpis — plutôt qu'un format figé
à quatre champs (total_revenue, total_quantity, best_product, best_region).
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm_provider import invoke_llm


def _summarize_kpis(kpis: dict[str, Any]) -> str:
    overview = kpis.get("overview", {})
    business_metrics = kpis.get("business_metrics", {})
    numeric_kpis = kpis.get("numeric_kpis", [])[:5]
    categorical_kpis = kpis.get("categorical_kpis", [])[:5]
    date_kpis = kpis.get("date_kpis", [])[:2]

    lines = [
        f"- Lignes : {overview.get('row_count', '—')}, "
        f"colonnes : {overview.get('column_count', '—')}",
        f"- Valeurs manquantes : {overview.get('missing_percentage', '—')} %",
        f"- Doublons : {overview.get('duplicate_percentage', '—')} %",
    ]

    if business_metrics:
        lines.append("- Métriques métier détectées :")
        for key, metric in business_metrics.items():
            lines.append(
                f"  - {metric.get('label', key)} "
                f"({metric.get('column')}) : {metric.get('value')}"
            )

    if numeric_kpis:
        lines.append("- Colonnes numériques principales :")
        for kpi in numeric_kpis:
            lines.append(
                f"  - {kpi['column']} : somme={kpi['sum']}, "
                f"moyenne={kpi['mean']}, min={kpi['minimum']}, max={kpi['maximum']}"
            )

    if categorical_kpis:
        lines.append("- Colonnes catégorielles principales :")
        for kpi in categorical_kpis:
            lines.append(
                f"  - {kpi['column']} : valeur dominante « {kpi['top_value']} » "
                f"({kpi['top_percentage']} %)"
            )

    if date_kpis:
        lines.append("- Colonnes temporelles :")
        for kpi in date_kpis:
            lines.append(
                f"  - {kpi['column']} : du {kpi['minimum'][:10]} au {kpi['maximum'][:10]} "
                f"({kpi['period_days']} jours)"
            )

    return "\n".join(lines)


def analyze_kpis(kpis: dict[str, Any]) -> str:
    """Fait rédiger par le LLM local une analyse métier des KPI génériques du dataset."""
    if not kpis:
        return "Aucun KPI disponible à analyser."

    summary = _summarize_kpis(kpis)

    prompt = f"""
Tu es un analyste Business Intelligence senior.

Voici les KPI calculés automatiquement sur le dataset actif :

{summary}

Ta réponse doit contenir, en français, de façon professionnelle et concise :

1. Résumé exécutif (2-3 phrases)
2. Points forts
3. Risques ou points de vigilance (qualité des données, valeurs manquantes, doublons...)
4. Recommandations concrètes
""".strip()

    return invoke_llm(prompt)
