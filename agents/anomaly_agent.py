"""Agent de détection d'anomalies, générique pour tout dataset actif.

Contrairement à l'ancienne version (voir legacy/agents/anomaly_agent.py),
cet agent ne dépend plus d'un fichier data/sales.csv figé : il détecte
lui-même les colonnes numériques pertinentes du dataset actif et applique
un modèle d'Isolation Forest dessus.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import IsolationForest

from agents.kpi_agent import detect_column_groups

MIN_ROWS_FOR_DETECTION = 10
MAX_NUMERIC_FEATURES = 6
CONTAMINATION = 0.1


def _select_numeric_features(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
) -> list[str]:
    """Garde les colonnes numériques les plus variables, dans une limite raisonnable."""
    if not numeric_columns:
        return []

    variances = (
        dataframe[numeric_columns]
        .var(numeric_only=True)
        .fillna(0)
        .sort_values(ascending=False)
    )
    return list(variances.head(MAX_NUMERIC_FEATURES).index)


def detect_anomalies(
    dataframe: pd.DataFrame,
    contamination: float = CONTAMINATION,
) -> dict[str, Any]:
    """Détecte les lignes anormales du dataset actif via Isolation Forest.

    Retourne un dictionnaire structuré (jamais un DataFrame brut) pour rester
    directement sérialisable en JSON, ce qui est nécessaire pour l'exposer
    en tant qu'outil MCP.
    """
    if dataframe is None or dataframe.empty:
        return {
            "applicable": False,
            "reason": "Aucun dataset actif.",
            "anomaly_count": 0,
            "anomalies": [],
            "features_used": [],
        }

    column_groups = detect_column_groups(dataframe)
    features = _select_numeric_features(dataframe, column_groups["numeric"])

    if len(features) < 2 or len(dataframe) < MIN_ROWS_FOR_DETECTION:
        return {
            "applicable": False,
            "reason": (
                "Pas assez de colonnes numériques ou de lignes pour une "
                "détection d'anomalies fiable (minimum 2 colonnes numériques "
                f"et {MIN_ROWS_FOR_DETECTION} lignes)."
            ),
            "anomaly_count": 0,
            "anomalies": [],
            "features_used": features,
        }

    working = dataframe[features].copy()
    working = working.apply(pd.to_numeric, errors="coerce")
    working = working.fillna(working.median(numeric_only=True))

    model = IsolationForest(contamination=contamination, random_state=42)
    predictions = model.fit_predict(working)

    anomalous_mask = predictions == -1
    anomalous_rows = dataframe.loc[anomalous_mask, features].copy()
    anomalous_rows = anomalous_rows.where(pd.notna(anomalous_rows), None)

    return {
        "applicable": True,
        "reason": None,
        "anomaly_count": int(anomalous_mask.sum()),
        "anomaly_percentage": round(float(anomalous_mask.mean()) * 100, 2),
        "features_used": features,
        "anomalies": anomalous_rows.head(20).astype(object).to_dict(orient="records"),
    }
