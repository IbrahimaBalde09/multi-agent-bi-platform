"""Qualité cellule par cellule : où sont les valeurs manquantes et aberrantes.

Une valeur est **aberrante** si elle sort de la plage de Tukey de sa colonne,
[Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR] : les mêmes bornes que celles calculées par
le profileur (agents/data_profiler_agent.py), pour que les comptes affichés
partout concordent.

Les numéros de ligne sont ceux des lignes de données, en commençant à 1
(la ligne d'en-têtes n'est pas comptée).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

MAX_LISTED = 25
MAX_GRID_ROWS = 50
PREVIEW_ROWS = 20


def _plain(value: Any) -> Any:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    return value


def _masks(dataframe: pd.DataFrame, profile: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    missing = dataframe.isna()
    outliers = pd.DataFrame(False, index=dataframe.index, columns=dataframe.columns)
    bounds: dict[str, tuple[float, float]] = {}
    for column in profile.get("columns", []):
        name, low, high = (
            column.get("name"),
            column.get("outlier_lower_bound"),
            column.get("outlier_upper_bound"),
        )
        if name in dataframe.columns and low is not None and high is not None:
            values = pd.to_numeric(dataframe[name], errors="coerce")
            outliers[name] = (values < low) | (values > high)
            bounds[name] = (float(low), float(high))
    return missing, outliers.fillna(False), bounds


def _grid(
    dataframe: pd.DataFrame, positions: list[int], missing: pd.DataFrame, outliers: pd.DataFrame
) -> dict[str, Any]:
    rows = []
    for position in positions:
        cells = []
        for column in dataframe.columns:
            kind = "missing" if missing.iat[position, missing.columns.get_loc(column)] else None
            if outliers.iat[position, outliers.columns.get_loc(column)]:
                kind = "outlier"
            cells.append([_plain(dataframe.iat[position, dataframe.columns.get_loc(column)]), kind])
        rows.append({"row": position + 1, "cells": cells})
    return {"columns": [str(c) for c in dataframe.columns], "rows": rows}


def cell_quality(dataframe: pd.DataFrame, profile: dict[str, Any]) -> dict[str, Any]:
    """Synthèse, détail par colonne et grilles annotées (aperçu et lignes à problème)."""
    missing, outliers, bounds = _masks(dataframe, profile)
    semantic = {c.get("name"): c.get("semantic_type") for c in profile.get("columns", [])}

    columns = []
    for name in dataframe.columns:
        missing_positions = missing.index[missing[name]].tolist()
        outlier_positions = outliers.index[outliers[name]].tolist()
        if not missing_positions and not outlier_positions:
            continue
        column_values = dataframe[name]
        low, high = bounds.get(name, (None, None))
        # Une borne située hors des valeurs observées n'apporte rien à
        # l'affichage (« âge de −57 à 146 ») : on ne garde que les bornes utiles.
        if low is not None:
            observed = pd.to_numeric(column_values, errors="coerce")
            low = low if low > observed.min() else None
            high = high if high < observed.max() else None
        columns.append(
            {
                "column": str(name),
                "type": semantic.get(name),
                "missing": len(missing_positions),
                "missing_rows": [dataframe.index.get_loc(i) + 1 for i in missing_positions[:MAX_LISTED]],
                "outliers": len(outlier_positions),
                "lower": _plain(low),
                "upper": _plain(high),
                "outlier_cells": [
                    {"row": dataframe.index.get_loc(i) + 1, "value": _plain(column_values.loc[i])}
                    for i in outlier_positions[:MAX_LISTED]
                ],
            }
        )
    columns.sort(key=lambda c: c["missing"] + c["outliers"], reverse=True)

    has_issue = (missing | outliers).any(axis=1).to_numpy()
    issue_positions = [int(p) for p in has_issue.nonzero()[0]]

    return {
        "missing_total": int(missing.to_numpy().sum()),
        "missing_columns": sum(1 for c in columns if c["missing"]),
        "outlier_total": int(outliers.to_numpy().sum()),
        "outlier_columns": sum(1 for c in columns if c["outliers"]),
        "rows_with_issues": len(issue_positions),
        "row_count": len(dataframe),
        "columns": columns,
        "preview": _grid(dataframe, list(range(min(PREVIEW_ROWS, len(dataframe)))), missing, outliers),
        "issue_grid": _grid(dataframe, issue_positions[:MAX_GRID_ROWS], missing, outliers),
    }
