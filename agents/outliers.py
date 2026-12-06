"""Règle unique des valeurs aberrantes, partagée par le profileur, le
nettoyeur et l'affichage cellule par cellule.

Une valeur est aberrante si elle sort de la **barrière extérieure de Tukey**
de sa colonne : [Q1 − 3 × IQR ; Q3 + 3 × IQR]. La barrière intérieure
(1,5 × IQR) signalait des centaines de valeurs parfaitement plausibles sur
des distributions asymétriques (1 154 sur un jeu de 5 500 patients ; 56 avec
la barrière extérieure).

Avec la barrière extérieure, une échelle discrète (note de 1 à 5, nombre
de médicaments) garde toutes ses valeurs dans la plage normale, tandis
qu'une faute de frappe (quantité 99 999) reste détectée.

Colonnes ignorées, où la notion n'a pas de sens :
- booléens et identifiants ;
- moins de 8 valeurs, ou moins de 3 valeurs distinctes ;
- IQR nul (valeur ultra-majoritaire : la règle signalerait tout le reste).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.semantics import is_identifier_name

TUKEY_K = 3.0
MIN_VALUES = 8


def outlier_bounds(series: pd.Series, name: object = None) -> tuple[float, float] | None:
    """Plage normale de la colonne, ou None si la règle ne s'applique pas."""
    if pd.api.types.is_bool_dtype(series) or (name is not None and is_identifier_name(name)):
        return None
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(values) < MIN_VALUES or values.nunique() < 3:
        return None
    q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0:
        return None
    return q1 - TUKEY_K * iqr, q3 + TUKEY_K * iqr


def outlier_mask(series: pd.Series, name: object = None) -> pd.Series:
    bounds = outlier_bounds(series, name)
    if bounds is None:
        return pd.Series(False, index=series.index)
    values = pd.to_numeric(series, errors="coerce")
    return ((values < bounds[0]) | (values > bounds[1])).fillna(False)
