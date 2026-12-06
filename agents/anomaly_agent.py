"""Agent de détection d'anomalies, générique pour tout dataset actif.

Ancienne méthode : Isolation Forest avec ``contamination=0.1``. Ce paramètre
**impose** la proportion d'anomalies : 10 % des lignes étaient signalées sur
n'importe quel jeu, y compris des données parfaitement saines (300 lignes
sur 3 000 tirages gaussiens propres). Le mode ``"auto"`` de scikit-learn ne
vaut pas mieux sur des données tabulaires (602 sur les mêmes 3 000).

Méthode actuelle, sans proportion imposée :

1. **Multivariée.** Isolation Forest fournit un score d'atypicité par ligne ;
   une ligne est anormale si son score passe sous la barrière extérieure de
   Tukey de la distribution des scores : Q1 − 3 × IQR.
2. **Univariée.** Une valeur est extrême si son z-score robuste
   (|x − médiane| / (1,4826 × MAD)) dépasse 5 : un seul chiffre aberrant
   (un montant saisi avec trois zéros de trop) suffit à signaler la ligne.

Sur des données saines le résultat est proche de zéro ; chaque ligne
signalée est accompagnée des colonnes qui l'expliquent.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from agents.kpi_agent import detect_column_groups
from agents.semantics import is_identifier_name

MIN_ROWS_FOR_DETECTION = 10
MAX_NUMERIC_FEATURES = 12
TUKEY_FAR_OUT = 3.0
ROBUST_Z_EXTREME = 5.0
ROBUST_Z_REASON = 3.5
MAX_REPORTED_ROWS = 20


def _select_numeric_features(dataframe: pd.DataFrame, numeric_columns: list[str]) -> list[str]:
    """Colonnes numériques exploitables : ni identifiants, ni constantes, peu de vides."""
    candidates = [
        c
        for c in numeric_columns
        if not is_identifier_name(c) and pd.to_numeric(dataframe[c], errors="coerce").nunique() > 2
    ]
    missing = dataframe[candidates].isna().mean() if candidates else pd.Series(dtype=float)
    return list(missing.sort_values(kind="stable").index[:MAX_NUMERIC_FEATURES])


def _robust_z(frame: pd.DataFrame) -> pd.DataFrame:
    median = frame.median()
    mad = (frame - median).abs().median() * 1.4826
    # MAD nulle (valeur ultra-majoritaire) : on se rabat sur l'IQR.
    iqr = (frame.quantile(0.75) - frame.quantile(0.25)) / 1.349
    scale = mad.where(mad > 0, iqr).replace(0, np.nan)
    return ((frame - median).abs() / scale).fillna(0.0)


def _not_applicable(reason: str, features: list[str]) -> dict[str, Any]:
    return {
        "applicable": False,
        "reason": reason,
        "anomaly_count": 0,
        "anomaly_percentage": 0.0,
        "anomalies": [],
        "features_used": features,
        "by_column": {},
    }


def detect_anomalies(dataframe: pd.DataFrame, contamination: float | None = None) -> dict[str, Any]:
    """Détecte les lignes nettement atypiques du dataset actif.

    ``contamination`` (facultatif) rétablit l'ancien mode à proportion fixe,
    pour qui veut explicitement « les X % les plus atypiques ».
    Retourne un dictionnaire sérialisable en JSON (outil MCP).
    """
    if dataframe is None or dataframe.empty:
        return _not_applicable("Aucun dataset actif.", [])

    features = _select_numeric_features(dataframe, detect_column_groups(dataframe)["numeric"])
    if len(features) < 2 or len(dataframe) < MIN_ROWS_FOR_DETECTION:
        return _not_applicable(
            "Pas assez de colonnes numériques ou de lignes pour une détection fiable "
            f"(minimum 2 colonnes numériques et {MIN_ROWS_FOR_DETECTION} lignes).",
            features,
        )

    values = dataframe[features].apply(pd.to_numeric, errors="coerce")
    filled = values.fillna(values.median())

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination if contamination else "auto",
        random_state=42,
    ).fit(filled)
    scores = model.score_samples(filled)
    z = _robust_z(filled)

    if contamination:
        mask = model.predict(filled) == -1
        method = f"Isolation Forest, proportion imposée de {contamination:.0%}"
    else:
        q1, q3 = np.percentile(scores, [25, 75])
        multivariate = scores < q1 - TUKEY_FAR_OUT * (q3 - q1)
        univariate = (z > ROBUST_Z_EXTREME).any(axis=1).to_numpy()
        mask = multivariate | univariate
        method = "Isolation Forest (barrière de Tukey Q1 − 3 IQR) et z-score robuste > 5"

    medians = filled.median()
    flagged = np.flatnonzero(mask)
    order = flagged[np.argsort(scores[flagged])][:MAX_REPORTED_ROWS]
    anomalies = []
    for position in order:
        row_z = z.iloc[position]
        reasons = [
            {
                "column": column,
                "value": _plain(values.iloc[position][column]),
                "median": _plain(medians[column]),
                "robust_z": round(float(row_z[column]), 1),
            }
            for column in row_z.sort_values(ascending=False).index[:3]
            if row_z[column] >= ROBUST_Z_REASON
        ]
        anomalies.append(
            {
                "row": int(dataframe.index[position]) + 1,
                "score": round(float(scores[position]), 4),
                "reasons": reasons,
            }
        )

    extreme_by_column = (z > ROBUST_Z_EXTREME).sum()
    by_column = {c: int(n) for c, n in extreme_by_column.sort_values(ascending=False).items() if n}

    return {
        "applicable": True,
        "reason": None,
        "method": method,
        "anomaly_count": int(mask.sum()),
        "anomaly_percentage": round(float(mask.mean()) * 100, 2),
        "features_used": features,
        "by_column": by_column,
        "anomalies": anomalies,
    }


def _plain(value: Any) -> float | int | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return int(number) if number.is_integer() else round(number, 2)
