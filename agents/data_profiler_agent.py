from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


NULL_LIKE_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "missing",
    "inconnu",
}


def _to_python_value(value: Any) -> Any:
    """
    Convertit les types NumPy/Pandas en valeurs Python simples
    compatibles avec Flask et Jinja.
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return round(float(value), 4)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, (int, float, bool, str)):
        return value

    return str(value)


def _normalize_text_value(value: Any) -> Any:
    """
    Nettoie légèrement une valeur textuelle sans modifier
    le DataFrame d'origine.
    """
    if not isinstance(value, str):
        return value

    cleaned = value.strip()

    if cleaned.lower() in NULL_LIKE_VALUES:
        return None

    return cleaned


def _is_probable_date_series(
    series: pd.Series,
    column_name: str,
) -> bool:
    """
    Détecte si une colonne est probablement une date.
    """
    normalized_name = str(column_name).strip().lower()

    date_keywords = (
        "date",
        "time",
        "timestamp",
        "created",
        "updated",
        "year",
        "month",
        "day",
        "annee",
        "mois",
        "jour",
    )

    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return False

    non_null = series.dropna()

    if non_null.empty:
        return False

    cleaned = non_null.map(_normalize_text_value).dropna()

    if cleaned.empty:
        return False

    sample = cleaned.head(200)

    parsed = pd.to_datetime(
        sample,
        errors="coerce",
        dayfirst=True,
    )

    valid_ratio = float(parsed.notna().mean())

    if any(keyword in normalized_name for keyword in date_keywords):
        return valid_ratio >= 0.40

    return valid_ratio >= 0.80


def _semantic_type(
    series: pd.Series,
    column_name: str,
) -> str:
    """
    Détermine un type sémantique simple.
    """
    if pd.api.types.is_bool_dtype(series):
        return "booléen"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"

    if pd.api.types.is_numeric_dtype(series):
        non_null = pd.to_numeric(
            series,
            errors="coerce",
        ).dropna()

        if non_null.empty:
            return "numérique"

        if np.all(np.isclose(non_null % 1, 0)):
            return "entier"

        return "décimal"

    if _is_probable_date_series(series, column_name):
        return "date"

    non_null_count = int(series.notna().sum())
    unique_count = int(series.nunique(dropna=True))

    normalized_name = str(column_name).strip().lower()

    if any(
        token in normalized_name
        for token in (
            "id",
            "identifier",
            "identifiant",
            "code",
            "email",
            "phone",
            "telephone",
            "name",
            "nom",
        )
    ):
        return "identifiant/texte"

    if non_null_count > 0:
        unique_ratio = unique_count / non_null_count

        if unique_count <= 50 or unique_ratio <= 0.20:
            return "catégoriel"

    return "texte"


def _detect_numeric_outliers(
    series: pd.Series,
) -> tuple[int, float | None, float | None]:
    """
    Détecte les outliers par méthode IQR.

    Les booléens sont explicitement exclus afin d'éviter
    l'erreur NumPy :
    "numpy boolean subtract is not supported".
    """
    if pd.api.types.is_bool_dtype(series):
        return 0, None, None

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if numeric.empty or len(numeric) < 4:
        return 0, None, None

    # Conversion explicite en float pour éviter toute opération
    # arithmétique sur des booléens NumPy.
    numeric = numeric.astype(float)

    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    iqr = q3 - q1

    if not np.isfinite(iqr) or iqr <= 0:
        return 0, q1, q3

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    mask = (
        (numeric < lower_bound)
        | (numeric > upper_bound)
    )

    return int(mask.sum()), lower_bound, upper_bound


def _safe_numeric_statistics(
    series: pd.Series,
) -> dict[str, Any]:
    """
    Calcule les statistiques numériques sans planter
    sur les booléens ou les valeurs invalides.
    """
    if pd.api.types.is_bool_dtype(series):
        return {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "outlier_count": 0,
            "outlier_lower_bound": None,
            "outlier_upper_bound": None,
        }

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if numeric.empty:
        return {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "outlier_count": 0,
            "outlier_lower_bound": None,
            "outlier_upper_bound": None,
        }

    numeric = numeric.astype(float)

    outlier_count, lower_bound, upper_bound = (
        _detect_numeric_outliers(numeric)
    )

    return {
        "minimum": _to_python_value(numeric.min()),
        "maximum": _to_python_value(numeric.max()),
        "mean": _to_python_value(numeric.mean()),
        "median": _to_python_value(numeric.median()),
        "standard_deviation": (
            _to_python_value(numeric.std())
            if len(numeric) > 1
            else 0
        ),
        "outlier_count": outlier_count,
        "outlier_lower_bound": _to_python_value(lower_bound),
        "outlier_upper_bound": _to_python_value(upper_bound),
    }


def _safe_date_statistics(
    series: pd.Series,
) -> dict[str, Any]:
    """
    Calcule les bornes temporelles d'une colonne date.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(
            series,
            errors="coerce",
        ).dropna()
    else:
        parsed = pd.to_datetime(
            series.map(_normalize_text_value),
            errors="coerce",
            dayfirst=True,
        ).dropna()

    if parsed.empty:
        return {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "outlier_count": 0,
            "outlier_lower_bound": None,
            "outlier_upper_bound": None,
        }

    return {
        "minimum": parsed.min().isoformat(),
        "maximum": parsed.max().isoformat(),
        "mean": None,
        "median": None,
        "standard_deviation": None,
        "outlier_count": 0,
        "outlier_lower_bound": None,
        "outlier_upper_bound": None,
    }


def _sample_values(
    series: pd.Series,
    limit: int = 5,
) -> list[Any]:
    """
    Retourne quelques exemples de valeurs non nulles.
    """
    values: list[Any] = []

    for value in series.dropna():
        normalized = _normalize_text_value(value)

        if normalized is None:
            continue

        serialized = _to_python_value(normalized)

        if serialized not in values:
            values.append(serialized)

        if len(values) >= limit:
            break

    return values


def _build_column_profile(
    dataframe: pd.DataFrame,
    column_name: str,
) -> dict[str, Any]:
    """
    Produit le profil détaillé d'une colonne.
    """
    series = dataframe[column_name]

    row_count = int(len(series))
    missing_count = int(series.isna().sum())
    non_null_count = row_count - missing_count
    unique_count = int(series.nunique(dropna=True))
    semantic_type = _semantic_type(series, column_name)

    if semantic_type in {"entier", "décimal", "numérique"}:
        statistics = _safe_numeric_statistics(series)

    elif semantic_type == "date":
        statistics = _safe_date_statistics(series)

    else:
        statistics = {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "outlier_count": 0,
            "outlier_lower_bound": None,
            "outlier_upper_bound": None,
        }

    return {
        "name": str(column_name),
        "column": str(column_name),
        "dtype": str(series.dtype),
        "semantic_type": semantic_type,
        "row_count": row_count,
        "non_null_count": non_null_count,
        "missing_count": missing_count,
        "missing_percentage": (
            round(missing_count / row_count * 100, 2)
            if row_count > 0
            else 0
        ),
        "unique_count": unique_count,
        "unique_percentage": (
            round(unique_count / non_null_count * 100, 2)
            if non_null_count > 0
            else 0
        ),
        "is_empty": bool(missing_count == row_count),
        "is_constant": bool(
            non_null_count > 0
            and unique_count <= 1
        ),
        "examples": _sample_values(series),
        **statistics,
    }


def _calculate_quality_score(
    dataframe: pd.DataFrame,
    missing_count: int,
    duplicate_count: int,
    outlier_count: int,
    empty_column_count: int,
    constant_column_count: int,
) -> float:
    """
    Calcule un score de qualité simple sur 100.

    Le score est volontairement explicable :
    - valeurs manquantes : jusqu'à -45 points ;
    - doublons : jusqu'à -20 points ;
    - outliers : jusqu'à -15 points ;
    - colonnes vides : jusqu'à -15 points ;
    - colonnes constantes : jusqu'à -5 points.
    """
    row_count = int(dataframe.shape[0])
    column_count = int(dataframe.shape[1])
    total_cells = row_count * column_count

    if total_cells == 0:
        return 0.0

    missing_ratio = missing_count / total_cells
    duplicate_ratio = (
        duplicate_count / row_count
        if row_count > 0
        else 0
    )
    outlier_ratio = outlier_count / total_cells
    empty_column_ratio = (
        empty_column_count / column_count
        if column_count > 0
        else 0
    )
    constant_column_ratio = (
        constant_column_count / column_count
        if column_count > 0
        else 0
    )

    score = 100.0
    score -= min(missing_ratio * 100 * 0.45, 45)
    score -= min(duplicate_ratio * 100 * 0.20, 20)
    score -= min(outlier_ratio * 100 * 0.15, 15)
    score -= min(empty_column_ratio * 100 * 0.15, 15)
    score -= min(constant_column_ratio * 100 * 0.05, 5)

    return round(max(0.0, min(100.0, score)), 2)


def profile_dataset(
    dataframe: pd.DataFrame,
) -> dict[str, Any]:
    """
    Produit un rapport de qualité générique pour un DataFrame.

    Cette version est compatible avec NumPy 2.x et exclut explicitement
    les colonnes booléennes des calculs IQR, ce qui empêche l'erreur :
    "numpy boolean subtract, the `-` operator is not supported".
    """
    if dataframe is None:
        raise ValueError(
            "Aucun dataset n'a été fourni au profiler."
        )

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "profile_dataset attend un objet pandas.DataFrame."
        )

    row_count = int(dataframe.shape[0])
    column_count = int(dataframe.shape[1])

    column_profiles = [
        _build_column_profile(
            dataframe,
            str(column),
        )
        for column in dataframe.columns
    ]

    missing_count = int(
        dataframe.isna().sum().sum()
    )

    duplicate_count = int(
        dataframe.duplicated().sum()
    )

    empty_columns = [
        item["name"]
        for item in column_profiles
        if item["is_empty"]
    ]

    constant_columns = [
        item["name"]
        for item in column_profiles
        if item["is_constant"]
    ]

    outlier_count = int(
        sum(
            int(item.get("outlier_count", 0) or 0)
            for item in column_profiles
        )
    )

    semantic_type_counts: dict[str, int] = {}

    for item in column_profiles:
        semantic_type = item["semantic_type"]

        semantic_type_counts[semantic_type] = (
            semantic_type_counts.get(
                semantic_type,
                0,
            )
            + 1
        )

    quality_score = _calculate_quality_score(
        dataframe=dataframe,
        missing_count=missing_count,
        duplicate_count=duplicate_count,
        outlier_count=outlier_count,
        empty_column_count=len(empty_columns),
        constant_column_count=len(constant_columns),
    )

    return {
        "row_count": row_count,
        "column_count": column_count,
        "missing_values": missing_count,
        "missing_count": missing_count,
        "missing_percentage": (
            round(
                missing_count
                / (row_count * column_count)
                * 100,
                2,
            )
            if row_count > 0 and column_count > 0
            else 0
        ),
        "duplicate_rows": duplicate_count,
        "duplicate_count": duplicate_count,
        "duplicate_percentage": (
            round(
                duplicate_count / row_count * 100,
                2,
            )
            if row_count > 0
            else 0
        ),
        "outlier_count": outlier_count,
        "empty_columns": empty_columns,
        "constant_columns": constant_columns,
        "semantic_type_counts": semantic_type_counts,
        "quality_score": quality_score,
        "columns": column_profiles,
    }
