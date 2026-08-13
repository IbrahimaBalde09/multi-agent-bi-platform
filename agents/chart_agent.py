from __future__ import annotations

from typing import Any

import pandas as pd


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
    charts: list[dict[str, Any]] = []

    # 1. Tendance temporelle de la première mesure numérique.
    if date_columns and numeric_columns:
        date_column = date_columns[0]
        value_column = numeric_columns[0]
        temp = pd.DataFrame({
            "date": pd.to_datetime(df[date_column], errors="coerce"),
            "value": pd.to_numeric(df[value_column], errors="coerce"),
        }).dropna()
        if not temp.empty:
            temp["period"] = temp["date"].dt.to_period("M").astype(str)
            grouped = temp.groupby("period", as_index=False)["value"].sum().tail(24)
            charts.append({
                "id": "chart_time",
                "title": f"Évolution de {value_column} par mois",
                "type": "line",
                "labels": grouped["period"].tolist(),
                "datasets": [{"label": value_column, "data": [_safe_number(v) for v in grouped["value"]]}],
            })

    # 2. Agrégation par catégorie.
    if categorical_columns and numeric_columns and len(charts) < max_charts:
        category = next((c for c in categorical_columns if c not in date_columns), categorical_columns[0])
        value_column = numeric_columns[0]
        temp = pd.DataFrame({
            "category": df[category].fillna("Inconnu").astype(str),
            "value": pd.to_numeric(df[value_column], errors="coerce"),
        }).dropna(subset=["value"])
        grouped = temp.groupby("category", as_index=False)["value"].sum().nlargest(12, "value")
        if not grouped.empty:
            charts.append({
                "id": "chart_category",
                "title": f"Top catégories par {value_column}",
                "type": "bar",
                "labels": grouped["category"].tolist(),
                "datasets": [{"label": value_column, "data": [_safe_number(v) for v in grouped["value"]]}],
            })

    # 3. Distribution de la première mesure.
    if numeric_columns and len(charts) < max_charts:
        value_column = numeric_columns[0]
        values = pd.to_numeric(df[value_column], errors="coerce").dropna()
        if values.nunique() > 1:
            bins = min(12, max(5, int(values.nunique() ** 0.5)))
            counts, edges = pd.cut(values, bins=bins, duplicates="drop", retbins=True)
            frequencies = counts.value_counts(sort=False)
            labels = [str(interval) for interval in frequencies.index]
            charts.append({
                "id": "chart_distribution",
                "title": f"Distribution de {value_column}",
                "type": "bar",
                "labels": labels,
                "datasets": [{"label": "Nombre de lignes", "data": [int(v) for v in frequencies.values]}],
            })

    # 4. Répartition de la première catégorie.
    if categorical_columns and len(charts) < max_charts:
        category = next((c for c in categorical_columns if c not in date_columns), categorical_columns[0])
        counts = df[category].fillna("Inconnu").astype(str).value_counts().head(8)
        if not counts.empty:
            charts.append({
                "id": "chart_share",
                "title": f"Répartition de {category}",
                "type": "doughnut",
                "labels": counts.index.tolist(),
                "datasets": [{"label": "Occurrences", "data": [int(v) for v in counts.values]}],
            })

    return charts[:max_charts]
