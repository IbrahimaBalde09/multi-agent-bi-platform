from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


IDENTIFIER_KEYWORDS = {
    "id",
    "identifier",
    "identifiant",
    "code",
    "numero",
    "number",
    "phone",
    "telephone",
    "postal"
}

REVENUE_KEYWORDS = {
    "revenue",
    "revenu",
    "sales",
    "vente",
    "ventes",
    "turnover",
    "chiffre_affaires",
    "amount",
    "montant",
    "total",
    "price",
    "prix"
}

QUANTITY_KEYWORDS = {
    "quantity",
    "quantite",
    "qty",
    "volume",
    "units",
    "unites"
}

DATE_KEYWORDS = {
    "date",
    "year",
    "annee",
    "month",
    "mois",
    "day",
    "jour",
    "timestamp",
    "created",
    "updated"
}


def serialize_number(value: Any) -> int | float | None:
    """
    Convertit les valeurs NumPy en types Python.
    """
    if value is None or pd.isna(value):
        return None

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return round(float(value), 4)

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        return round(value, 4)

    return None


def normalize_name(value: str) -> str:
    """
    Normalise un nom pour la détection sémantique.
    """
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def contains_keyword(
    column_name: str,
    keywords: set[str]
) -> bool:
    normalized_name = normalize_name(
        column_name
    )

    return any(
        keyword in normalized_name
        for keyword in keywords
    )


def is_identifier_by_name(column_name: str) -> bool:
    """Un nom de colonne évoquant explicitement un identifiant (id, code, ...)."""
    return contains_keyword(
        normalize_name(column_name),
        IDENTIFIER_KEYWORDS
    )


def is_identifier_by_uniqueness(series: pd.Series) -> bool:
    """
    Heuristique de repli pour les colonnes textuelles quasi-uniques
    (ex : référence client, UUID) qui ne portent pas un nom explicite.

    N'est pertinente QUE pour des colonnes déjà écartées du typage
    numérique/date/booléen : un identifiant métier explicite (ex. "id")
    est déjà capturé par is_identifier_by_name, et une colonne numérique
    ou une date quasi-unique (ex. une ligne par jour) ne doit jamais être
    classée comme identifiant seulement à cause d'un fort taux d'unicité.
    """
    non_null_count = int(
        series.notna().sum()
    )

    if non_null_count == 0:
        return False

    unique_ratio = (
        series.nunique(dropna=True)
        / non_null_count
    )

    return unique_ratio >= 0.98


def is_identifier_column(
    series: pd.Series,
    column_name: str
) -> bool:
    """
    Conservée pour compatibilité ascendante. Préférer is_identifier_by_name
    et is_identifier_by_uniqueness séparément dans detect_column_groups,
    qui doit typer numérique/date/booléen AVANT d'appliquer l'heuristique
    d'unicité (voir is_identifier_by_uniqueness).
    """
    return (
        is_identifier_by_name(column_name)
        or is_identifier_by_uniqueness(series)
    )


def detect_column_groups(
    dataframe: pd.DataFrame
) -> dict:
    """
    Classe automatiquement les colonnes du dataset.

    Ordre volontaire : un identifiant nommé explicitement (id, code...)
    est toujours prioritaire ; ensuite booléen, date puis numérique sont
    testés par type réel AVANT l'heuristique d'unicité, pour ne pas
    classer à tort une date quasi-unique (une ligne par jour) ou une
    métrique numérique peu répétée (ex. un montant précis) comme un
    identifiant.
    """
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    date_columns: list[str] = []
    identifier_columns: list[str] = []
    boolean_columns: list[str] = []

    for column in dataframe.columns:
        series = dataframe[column]
        column_name = str(column)

        if is_identifier_by_name(
            column_name
        ):
            identifier_columns.append(
                column_name
            )
            continue

        if pd.api.types.is_bool_dtype(series):
            boolean_columns.append(
                column_name
            )
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            date_columns.append(
                column_name
            )
            continue

        if contains_keyword(
            column_name,
            DATE_KEYWORDS
        ):
            converted = pd.to_datetime(
                series,
                errors="coerce"
            )

            valid_ratio = (
                converted.notna().mean()
                if len(converted) > 0
                else 0
            )

            if valid_ratio >= 0.60:
                date_columns.append(
                    column_name
                )
                continue

        if pd.api.types.is_numeric_dtype(series):
            numeric_columns.append(
                column_name
            )
            continue

        if is_identifier_by_uniqueness(series):
            identifier_columns.append(
                column_name
            )
            continue

        unique_count = int(
            series.nunique(dropna=True)
        )

        if unique_count <= 100:
            categorical_columns.append(
                column_name
            )

    return {
        "numeric": numeric_columns,
        "categorical": categorical_columns,
        "dates": date_columns,
        "identifiers": identifier_columns,
        "boolean": boolean_columns
    }


def calculate_numeric_kpis(
    dataframe: pd.DataFrame,
    numeric_columns: list[str]
) -> list[dict]:
    """
    Calcule les statistiques principales des colonnes numériques.
    """
    numeric_kpis: list[dict] = []

    for column in numeric_columns:
        series = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        numeric_kpis.append({
            "column": column,
            "count": int(series.count()),
            "sum": serialize_number(
                series.sum()
            ),
            "mean": serialize_number(
                series.mean()
            ),
            "median": serialize_number(
                series.median()
            ),
            "minimum": serialize_number(
                series.min()
            ),
            "maximum": serialize_number(
                series.max()
            ),
            "standard_deviation": (
                serialize_number(
                    series.std()
                )
                if len(series) > 1
                else 0
            )
        })

    return numeric_kpis


def calculate_categorical_kpis(
    dataframe: pd.DataFrame,
    categorical_columns: list[str]
) -> list[dict]:
    """
    Détermine les valeurs dominantes des colonnes catégorielles.
    """
    categorical_kpis: list[dict] = []

    for column in categorical_columns:
        series = dataframe[column].dropna()

        if series.empty:
            continue

        counts = series.astype(
            str
        ).value_counts()

        top_value = str(
            counts.index[0]
        )

        top_count = int(
            counts.iloc[0]
        )

        categorical_kpis.append({
            "column": column,
            "unique_count": int(
                series.nunique()
            ),
            "top_value": top_value,
            "top_count": top_count,
            "top_percentage": round(
                top_count / len(series) * 100,
                2
            )
        })

    return categorical_kpis


def calculate_date_kpis(
    dataframe: pd.DataFrame,
    date_columns: list[str]
) -> list[dict]:
    """
    Calcule la plage temporelle de chaque colonne de dates.
    """
    date_kpis: list[dict] = []

    for column in date_columns:
        converted = pd.to_datetime(
            dataframe[column],
            errors="coerce"
        ).dropna()

        if converted.empty:
            continue

        minimum_date = converted.min()
        maximum_date = converted.max()

        date_kpis.append({
            "column": column,
            "minimum": minimum_date.isoformat(),
            "maximum": maximum_date.isoformat(),
            "period_days": int(
                (
                    maximum_date
                    - minimum_date
                ).days
            ),
            "valid_count": int(
                converted.count()
            )
        })

    return date_kpis


def detect_business_metrics(
    dataframe: pd.DataFrame,
    numeric_columns: list[str]
) -> dict:
    """
    Détecte quelques métriques métier probables à partir
    des noms de colonnes.
    """
    detected_metrics: dict = {}

    revenue_columns = [
        column
        for column in numeric_columns
        if contains_keyword(
            column,
            REVENUE_KEYWORDS
        )
    ]

    quantity_columns = [
        column
        for column in numeric_columns
        if contains_keyword(
            column,
            QUANTITY_KEYWORDS
        )
    ]

    if revenue_columns:
        revenue_column = revenue_columns[0]

        revenue_series = pd.to_numeric(
            dataframe[revenue_column],
            errors="coerce"
        )

        detected_metrics["primary_amount"] = {
            "column": revenue_column,
            "label": "Montant total",
            "value": serialize_number(
                revenue_series.sum()
            ),
            "average": serialize_number(
                revenue_series.mean()
            )
        }

    if quantity_columns:
        quantity_column = quantity_columns[0]

        quantity_series = pd.to_numeric(
            dataframe[quantity_column],
            errors="coerce"
        )

        detected_metrics["primary_quantity"] = {
            "column": quantity_column,
            "label": "Quantité totale",
            "value": serialize_number(
                quantity_series.sum()
            ),
            "average": serialize_number(
                quantity_series.mean()
            )
        }

    return detected_metrics


def calculate_dynamic_kpis(
    dataframe: pd.DataFrame
) -> dict:
    """
    Produit des KPI génériques pour n'importe quel dataset.
    """
    if dataframe is None:
        raise ValueError(
            "Aucun dataset n'a été fourni."
        )

    row_count = int(
        dataframe.shape[0]
    )

    column_count = int(
        dataframe.shape[1]
    )

    column_groups = detect_column_groups(
        dataframe
    )

    missing_count = int(
        dataframe.isna().sum().sum()
    )

    duplicate_count = int(
        dataframe.duplicated().sum()
    )

    return {
        "overview": {
            "row_count": row_count,
            "column_count": column_count,
            "missing_count": missing_count,
            "missing_percentage": (
                round(
                    missing_count
                    / (row_count * column_count)
                    * 100,
                    2
                )
                if row_count > 0
                and column_count > 0
                else 0
            ),
            "duplicate_count": duplicate_count,
            "duplicate_percentage": (
                round(
                    duplicate_count
                    / row_count
                    * 100,
                    2
                )
                if row_count > 0
                else 0
            )
        },
        "column_groups": column_groups,
        "business_metrics": detect_business_metrics(
            dataframe,
            column_groups["numeric"]
        ),
        "numeric_kpis": calculate_numeric_kpis(
            dataframe,
            column_groups["numeric"]
        ),
        "categorical_kpis": calculate_categorical_kpis(
            dataframe,
            column_groups["categorical"]
        ),
        "date_kpis": calculate_date_kpis(
            dataframe,
            column_groups["dates"]
        )
    }


def calculate_kpis(
    dataframe: pd.DataFrame
) -> dict:
    """
    Alias conservé pour simplifier la migration
    de l'ancien projet.
    """
    return calculate_dynamic_kpis(
        dataframe
    )