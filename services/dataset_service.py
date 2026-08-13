from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np
import pandas as pd


DEFAULT_TABLE_NAME = "dataset"


def normalize_identifier(value: str) -> str:
    """
    Transforme un nom de table ou de colonne en identifiant SQL sûr.

    Exemple :
        "Chiffre d'affaires (€)" -> "chiffre_d_affaires"
    """
    normalized = unicodedata.normalize(
        "NFKD",
        str(value)
    )

    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )

    normalized = normalized.lower().strip()

    normalized = re.sub(
        r"[^a-z0-9_]+",
        "_",
        normalized
    )

    normalized = re.sub(
        r"_+",
        "_",
        normalized
    )

    normalized = normalized.strip("_")

    if not normalized:
        normalized = "colonne"

    if normalized[0].isdigit():
        normalized = f"col_{normalized}"

    return normalized


def make_unique_identifiers(columns) -> list[str]:
    """
    Normalise les noms de colonnes et garantit leur unicité.
    """
    counters: dict[str, int] = {}
    normalized_columns: list[str] = []

    for column in columns:
        base_name = normalize_identifier(str(column))

        if base_name not in counters:
            counters[base_name] = 1
            normalized_columns.append(base_name)
            continue

        counters[base_name] += 1

        normalized_columns.append(
            f"{base_name}_{counters[base_name]}"
        )

    return normalized_columns


def prepare_dataframe_for_sql(
    dataframe: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Prépare un DataFrame avant son import dans SQLite.

    Retourne :
        - le DataFrame préparé ;
        - le mapping ancien nom -> nouveau nom.
    """
    prepared = dataframe.copy()

    original_columns = [
        str(column)
        for column in prepared.columns
    ]

    normalized_columns = make_unique_identifiers(
        prepared.columns
    )

    mapping = dict(
        zip(
            original_columns,
            normalized_columns
        )
    )

    prepared.columns = normalized_columns

    for column in prepared.columns:
        series = prepared[column]

        if pd.api.types.is_datetime64_any_dtype(series):
            prepared[column] = series.astype("string")

        elif pd.api.types.is_bool_dtype(series):
            prepared[column] = series.astype("Int64")

        elif pd.api.types.is_object_dtype(series):
            prepared[column] = series.apply(
                lambda value: (
                    value.isoformat()
                    if isinstance(value, pd.Timestamp)
                    else value
                )
            )

    prepared = prepared.replace(
        {
            np.nan: None,
            pd.NA: None,
            np.inf: None,
            -np.inf: None
        }
    )

    return prepared, mapping


def create_dataset_database(
    dataframe: pd.DataFrame,
    database_path: Path,
    table_name: str = DEFAULT_TABLE_NAME
) -> dict:
    """
    Enregistre un DataFrame dans une base SQLite.

    La table créée devient la source utilisée par le SQL Agent.
    """
    if dataframe is None or dataframe.empty:
        raise ValueError(
            "Impossible de créer une base SQL à partir "
            "d'un dataset vide."
        )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    normalized_table_name = normalize_identifier(
        table_name
    )

    prepared_dataframe, column_mapping = (
        prepare_dataframe_for_sql(dataframe)
    )

    with sqlite3.connect(database_path) as connection:
        prepared_dataframe.to_sql(
            normalized_table_name,
            connection,
            if_exists="replace",
            index=False
        )

    return {
        "database_path": str(database_path),
        "table_name": normalized_table_name,
        "row_count": int(
            prepared_dataframe.shape[0]
        ),
        "column_count": int(
            prepared_dataframe.shape[1]
        ),
        "columns": list(
            prepared_dataframe.columns
        ),
        "column_mapping": column_mapping
    }


def read_dataset_database(
    database_path: Path,
    table_name: str = DEFAULT_TABLE_NAME
) -> pd.DataFrame:
    """
    Recharge le dataset stocké dans SQLite.
    """
    if not database_path.exists():
        raise FileNotFoundError(
            f"Base dataset introuvable : {database_path}"
        )

    normalized_table_name = normalize_identifier(
        table_name
    )

    query = (
        f'SELECT * FROM "{normalized_table_name}"'
    )

    with sqlite3.connect(database_path) as connection:
        return pd.read_sql_query(
            query,
            connection
        )


def get_sql_schema(
    database_path: Path,
    table_name: str = DEFAULT_TABLE_NAME
) -> list[dict]:
    """
    Retourne le schéma SQL de la table active.
    """
    if not database_path.exists():
        raise FileNotFoundError(
            f"Base dataset introuvable : {database_path}"
        )

    normalized_table_name = normalize_identifier(
        table_name
    )

    query = (
        f'PRAGMA table_info("{normalized_table_name}")'
    )

    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(query).fetchall()

    return [
        {
            "position": row[0],
            "name": row[1],
            "type": row[2],
            "not_null": bool(row[3]),
            "default": row[4],
            "primary_key": bool(row[5])
        }
        for row in rows
    ]


def delete_dataset_database(
    database_path: Path
) -> None:
    """
    Supprime la base SQLite associée au dataset.
    """
    if database_path.exists():
        database_path.unlink()