from __future__ import annotations

from pathlib import Path
import sqlite3

import pandas as pd

from agents.query_validator import (
    apply_result_limit,
    clean_sql_query,
    validate_against_database,
    validate_sql_syntax_and_policy,
)


def validate_read_only_query(query: str) -> None:
    """
    Compatibilité avec l'ancienne API.

    Pour une validation complète des tables et colonnes, utilisez
    validate_against_database().
    """
    validate_sql_syntax_and_policy(query)


def run_sql(
    query: str,
    database_path: str | Path,
    max_rows: int = 1000,
    table_name: str = "dataset",
) -> pd.DataFrame:
    """
    Exécute une requête SQLite strictement en lecture seule.

    Sécurité :
    - SELECT et WITH uniquement ;
    - une seule instruction ;
    - commentaires interdits ;
    - table autorisée contrôlée ;
    - colonnes et syntaxe vérifiées par SQLite avant exécution ;
    - limite réellement appliquée dans SQLite.
    """
    cleaned_query = clean_sql_query(query)
    database_path = Path(database_path)

    validated_query = validate_against_database(
        query=cleaned_query,
        database_path=database_path,
        allowed_tables={table_name},
    )

    limited_query = apply_result_limit(
        query=validated_query,
        max_rows=max_rows,
    )

    connection_uri = f"file:{database_path.resolve()}?mode=ro"

    try:
        with sqlite3.connect(connection_uri, uri=True) as connection:
            connection.execute("PRAGMA query_only = ON")
            dataframe = pd.read_sql_query(limited_query, connection)

    except (sqlite3.DatabaseError, pd.errors.DatabaseError) as exception:
        raise ValueError(f"Erreur SQL : {exception}") from exception

    was_truncated = len(dataframe) > max_rows
    if was_truncated:
        dataframe = dataframe.head(max_rows).copy()

    dataframe.attrs["was_truncated"] = was_truncated
    dataframe.attrs["max_rows"] = max_rows
    dataframe.attrs["validated_sql"] = validated_query

    return dataframe
