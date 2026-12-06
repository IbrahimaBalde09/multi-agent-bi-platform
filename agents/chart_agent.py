from __future__ import annotations

from typing import Any

import pandas as pd

from agents.kpi_agent import detect_column_groups, pick_primary_measure
from agents.timeseries import monthly_series

DATE_HINTS = ("date", "time", "jour", "mois", "annee", "year", "month")


def _safe_number(value: Any) -> float | int | None:
    if pd.isna(value):
        return None
    number = float(value)
    return int(number) if number.is_integer() else round(number, 4)


def _detect_date_columns(dataframe: pd.DataFrame) -> list[str]:
    detected: list[str] = []
    for column in dataframe.columns:
        series = dataframe[column]
        name = str(column).lower()
        if pd.api.types.is_datetime64_any_dtype(series):
            detected.append(str(column))
            continue
        if any(hint in name for hint in DATE_HINTS):
            parsed = pd.to_datetime(series, errors="coerce")
            if parsed.notna().mean() >= 0.6:
                detected.append(str(column))
    return detected


def _interval_label(interval: pd.Interval, values: pd.Series) -> str:
    """(14.933, 23.375] -> « 15 – 23 » ; garde des décimales si l'échelle l'exige."""
    span = float(values.max() - values.min())
    decimals = 0 if span >= 20 else 1 if span >= 2 else 2

    def fmt(x: float) -> str:
        text = f"{x:,.{decimals}f}".replace(",", "\u202f").replace(".", ",")
        return text

    left = max(float(interval.left), float(values.min()))
    return f"{fmt(left)} – {fmt(float(interval.right))}"


def _pick_category(df: pd.DataFrame, candidates: list[str]) -> str:
    """Catégorie lisible : de 3 à 20 valeurs de préférence, sinon la moins dispersée."""
    ranked = sorted(
        candidates, key=lambda c: (not 3 <= df[c].nunique(dropna=True) <= 20, df[c].nunique(dropna=True))
    )
    return ranked[0]


def generate_chart_specs(dataframe: pd.DataFrame, max_charts: int = 4) -> list[dict[str, Any]]:
    """Construit des configurations Chart.js génériques et sérialisables en JSON."""
    if dataframe is None or dataframe.empty:
        return []

    df = dataframe.copy()
    numeric_columns = [
        str(column)
        for column in df.select_dtypes(include="number").columns
        if not pd.api.types.is_bool_dtype(df[column])
    ]
    categorical_columns = [
        str(column)
        for column in df.columns
        if str(column) not in numeric_columns
        and df[column].nunique(dropna=True) > 1
        and df[column].nunique(dropna=True) <= 50
    ]
    date_columns = _detect_date_columns(df)
    try:
        groups = detect_column_groups(df)
        excluded = set(groups.get("identifiers", []))
        date_columns = [c for c in date_columns if c in groups.get("dates", date_columns)] or date_columns
    except Exception:  # noqa: BLE001 - la détection fine est un bonus
        excluded = set()
    numeric_columns = [c for c in numeric_columns if c not in excluded and c not in date_columns]
    categorical_columns = [c for c in categorical_columns if c not in excluded and c not in date_columns]
    measure, additive = pick_primary_measure(df, numeric_columns) if numeric_columns else (None, True)
    aggregate = "sum" if additive else "mean"
    agg_label = "Total" if additive else "Moyenne"
    category_choice = _pick_category(df, categorical_columns) if categorical_columns else None
    charts: list[dict[str, Any]] = []

    # 1. Tendance mensuelle de la mesure métier (mois incomplets écartés).
    if date_columns and measure:
        series = monthly_series(df, date_columns[0], measure, additive)
        grouped = series.frame.tail(24)
        if len(grouped) >= 2:
            title = f"Total mensuel de {measure}" if additive else f"Moyenne mensuelle de {measure}"
            charts.append(
                {
                    "id": "chart_time",
                    "title": title,
                    "note": (
                        "Mois incomplets écartés : " + ", ".join(series.dropped) if series.dropped else None
                    ),
                    "type": "line",
                    "labels": grouped["period"].tolist(),
                    "datasets": [{"label": measure, "data": [_safe_number(v) for v in grouped["value"]]}],
                }
            )

    # 2. Agrégation par catégorie.
    if categorical_columns and numeric_columns and len(charts) < max_charts:
        category = category_choice
        value_column = measure
        temp = pd.DataFrame(
            {
                "category": df[category].fillna("Inconnu").astype(str),
                "value": pd.to_numeric(df[value_column], errors="coerce"),
            }
        ).dropna(subset=["value"])
        grouped = temp.groupby("category", as_index=False)["value"].agg(aggregate).nlargest(12, "value")
        if not grouped.empty:
            charts.append(
                {
                    "id": "chart_category",
                    "title": f"{agg_label} de {value_column} par {category}",
                    "type": "bar",
                    "labels": grouped["category"].tolist(),
                    "datasets": [
                        {"label": value_column, "data": [_safe_number(v) for v in grouped["value"]]}
                    ],
                }
            )

    # 3. Distribution de la première mesure.
    if numeric_columns and len(charts) < max_charts:
        value_column = measure
        values = pd.to_numeric(df[value_column], errors="coerce").dropna()
        if values.nunique() > 1:
            # Intervalles calculés entre les percentiles 1 et 99 : quelques
            # valeurs extrêmes écraseraient sinon tout l'histogramme dans une
            # seule barre. Les extrêmes rejoignent les barres de bord.
            low, high = (float(q) for q in values.quantile([0.01, 0.99]))
            clipped = values.clip(low, high) if high > low else values
            bins = min(12, max(5, int(clipped.nunique() ** 0.5)))
            counts = pd.cut(clipped, bins=bins, duplicates="drop", include_lowest=True)
            frequencies = counts.value_counts(sort=False)
            labels = [_interval_label(interval, clipped) for interval in frequencies.index]
            if high > low and values.min() < low:
                labels[0] = "≤ " + labels[0].split(" – ")[1]
            if high > low and values.max() > high:
                labels[-1] = "≥ " + labels[-1].split(" – ")[0]
            charts.append(
                {
                    "id": "chart_distribution",
                    "title": f"Distribution de {value_column}",
                    "type": "bar",
                    "labels": labels,
                    "datasets": [{"label": "Nombre de lignes", "data": [int(v) for v in frequencies.values]}],
                }
            )

    # 4. Répartition de la première catégorie.
    if categorical_columns and len(charts) < max_charts:
        category = category_choice
        counts = df[category].fillna("Inconnu").astype(str).value_counts().head(8)
        if not counts.empty:
            charts.append(
                {
                    "id": "chart_share",
                    "title": f"Répartition de {category}",
                    "type": "doughnut",
                    "labels": counts.index.tolist(),
                    "datasets": [{"label": "Occurrences", "data": [int(v) for v in counts.values]}],
                }
            )

    return charts[:max_charts]
