"""Agent de prévision, générique pour tout dataset actif.

Contrairement à l'ancienne version (voir legacy/agents/forecast_agent.py),
cet agent détecte lui-même une colonne de date et une métrique numérique
pertinente dans le dataset actif, plutôt que de dépendre d'un fichier
data/sales.csv figé avec des colonnes "date" et "revenue" fixes.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.linear_model import LinearRegression

from agents.kpi_agent import detect_column_groups, pick_primary_measure
from agents.semantics import is_additive_name
from agents.timeseries import monthly_series

MIN_PERIODS_FOR_FORECAST = 3


def _pick_forecast_metric(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    preferred_metric: str | None,
) -> tuple[str | None, bool]:
    """Métrique demandée si elle existe, sinon la mesure métier détectée
    (chiffre d'affaires...) plutôt que « la colonne la plus variable »."""
    if preferred_metric and preferred_metric in numeric_columns:
        return preferred_metric, is_additive_name(preferred_metric)
    return pick_primary_measure(dataframe, numeric_columns)


def forecast_metric(
    dataframe: pd.DataFrame,
    metric: str | None = None,
) -> dict[str, Any]:
    """Prévoit la prochaine période d'une métrique numérique par régression linéaire.

    Retourne un dictionnaire structuré et sérialisable en JSON (utilisé
    aussi bien par le pipeline LangGraph que par l'outil MCP correspondant).
    """
    if dataframe is None or dataframe.empty:
        return {
            "applicable": False,
            "reason": "Aucun dataset actif.",
            "metric": None,
            "prediction": None,
        }

    column_groups = detect_column_groups(dataframe)
    date_columns = column_groups["dates"]
    numeric_columns = column_groups["numeric"]

    selected_metric, additive = _pick_forecast_metric(dataframe, numeric_columns, metric)

    if not date_columns or not selected_metric:
        return {
            "applicable": False,
            "reason": (
                "Le dataset ne contient pas à la fois une colonne de date "
                "reconnue et une colonne numérique exploitable pour une "
                "prévision temporelle."
            ),
            "metric": selected_metric,
            "prediction": None,
        }

    date_column = date_columns[0]
    series = monthly_series(dataframe, date_column, selected_metric, additive)
    monthly = series.frame

    if monthly.empty:
        return {
            "applicable": False,
            "reason": "Impossible d'exploiter la colonne de date ou la métrique choisie.",
            "metric": selected_metric,
            "prediction": None,
        }

    monthly["period_index"] = range(len(monthly))

    if len(monthly) < MIN_PERIODS_FOR_FORECAST:
        return {
            "applicable": False,
            "reason": (
                f"Historique trop court pour une prévision fiable "
                f"(minimum {MIN_PERIODS_FOR_FORECAST} périodes mensuelles, "
                f"{len(monthly)} disponible(s))."
            ),
            "metric": selected_metric,
            "prediction": None,
        }

    model = LinearRegression()
    model.fit(monthly[["period_index"]], monthly["value"])

    next_period_index = int(monthly["period_index"].max()) + 1
    next_periods = pd.DataFrame({"period_index": [next_period_index]})
    prediction = float(model.predict(next_periods)[0])

    trend = "hausse" if model.coef_[0] > 0 else "baisse"

    return {
        "applicable": True,
        "reason": None,
        "metric": selected_metric,
        "date_column": date_column,
        "periods_used": len(monthly),
        "aggregation": series.aggregation,
        "excluded_partial_periods": series.dropped,
        "trend": trend,
        "prediction": round(prediction, 2),
        "history": [
            {"period": str(row["period"]), "value": round(float(row["value"]), 2)}
            for _, row in monthly.iterrows()
        ],
    }
