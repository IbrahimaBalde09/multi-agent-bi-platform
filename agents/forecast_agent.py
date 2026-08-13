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

from agents.kpi_agent import detect_column_groups

MIN_PERIODS_FOR_FORECAST = 3


def _pick_forecast_metric(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    preferred_metric: str | None,
) -> str | None:
    if preferred_metric and preferred_metric in numeric_columns:
        return preferred_metric

    if not numeric_columns:
        return None

    variances = (
        dataframe[numeric_columns]
        .var(numeric_only=True)
        .fillna(0)
        .sort_values(ascending=False)
    )
    return str(variances.index[0]) if len(variances) else None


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

    selected_metric = _pick_forecast_metric(dataframe, numeric_columns, metric)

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
    working = dataframe[[date_column, selected_metric]].copy()
    working[date_column] = pd.to_datetime(working[date_column], errors="coerce")
    working[selected_metric] = pd.to_numeric(working[selected_metric], errors="coerce")
    working = working.dropna(subset=[date_column, selected_metric])

    if working.empty:
        return {
            "applicable": False,
            "reason": "Impossible d'exploiter la colonne de date ou la métrique choisie.",
            "metric": selected_metric,
            "prediction": None,
        }

    monthly = (
        working.groupby(working[date_column].dt.to_period("M"))[selected_metric]
        .sum()
        .reset_index()
    )
    monthly = monthly.rename(columns={date_column: "period"})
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
    model.fit(monthly[["period_index"]], monthly[selected_metric])

    next_period_index = int(monthly["period_index"].max()) + 1
    next_periods = pd.DataFrame({"period_index": [next_period_index]})
    prediction = float(model.predict(next_periods)[0])

    trend = "hausse" if model.coef_[0] > 0 else "baisse"

    return {
        "applicable": True,
        "reason": None,
        "metric": selected_metric,
        "date_column": date_column,
        "periods_used": int(len(monthly)),
        "trend": trend,
        "prediction": round(prediction, 2),
        "history": [
            {"period": str(row["period"]), "value": round(float(row[selected_metric]), 2)}
            for _, row in monthly.iterrows()
        ],
    }
