"""Série mensuelle d'une mesure, partagée par l'agent graphique et la prévision.

Additionner une mesure sur un mois que les données ne couvrent qu'en partie
fabrique une fausse chute (ou une fausse montée) : si l'export s'arrête le
3 août, « août » ne contient que trois jours de ventes. Une moyenne sur ces
trois jours repose sur trop peu de lignes et produit un pic tout aussi
trompeur. On écarte donc le premier et le dernier mois quand ils sont
incomplets, quelle que soit l'agrégation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

MIN_PERIODS = 3
# Tolérance en jours : un export arrêté le 28 d'un mois de 31 jours est
# considéré complet, le 20 ne l'est pas.
EDGE_TOLERANCE_DAYS = 3


@dataclass
class MonthlySeries:
    frame: pd.DataFrame  # colonnes : period (str), value (float)
    aggregation: str  # "somme" ou "moyenne"
    dropped: list[str] = field(default_factory=list)


def monthly_series(dataframe: pd.DataFrame, date_column: str, measure: str, additive: bool) -> MonthlySeries:
    working = pd.DataFrame(
        {
            "date": pd.to_datetime(dataframe[date_column], errors="coerce"),
            "value": pd.to_numeric(dataframe[measure], errors="coerce"),
        }
    ).dropna()
    aggregation = "somme" if additive else "moyenne"
    if working.empty:
        return MonthlySeries(pd.DataFrame(columns=["period", "value"]), aggregation)

    working["period"] = working["date"].dt.to_period("M")
    grouped = working.groupby("period")["value"].agg("sum" if additive else "mean")
    dropped: list[str] = []

    if len(grouped) > MIN_PERIODS:
        first, last = working["date"].min(), working["date"].max()
        if first.day > 1 + EDGE_TOLERANCE_DAYS:
            dropped.append(str(grouped.index[0]))
            grouped = grouped.iloc[1:]
        if len(grouped) > MIN_PERIODS and last.day < last.days_in_month - EDGE_TOLERANCE_DAYS:
            dropped.append(str(grouped.index[-1]))
            grouped = grouped.iloc[:-1]

    frame = pd.DataFrame({"period": grouped.index.astype(str), "value": grouped.to_numpy(dtype=float)})
    return MonthlySeries(frame.reset_index(drop=True), aggregation, dropped)
