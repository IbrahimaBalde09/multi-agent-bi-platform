"""Tests de agents.query_validator : le garde-fou de sécurité SQL du SQL Agent.

Ces requêtes SQL sont générées par un LLM (nl_sql_agent) ou saisies
librement par l'utilisateur (éditeur SQL manuel), donc leur validation
avant exécution est une surface de sécurité critique.
"""

from __future__ import annotations

import pytest

from agents.query_validator import validate_against_database, validate_sql_syntax_and_policy


@pytest.mark.parametrize(
    "forbidden_query",
    [
        "DROP TABLE dataset",
        "DELETE FROM dataset",
        "UPDATE dataset SET revenue = 0",
        "INSERT INTO dataset VALUES (1, 2, 3)",
        "ALTER TABLE dataset ADD COLUMN hacked TEXT",
        "SELECT * FROM dataset; DROP TABLE dataset;",
        "SELECT * FROM dataset -- commentaire",
    ],
)
def test_rejects_non_read_only_or_multi_statement_queries(forbidden_query):
    with pytest.raises(ValueError):
        validate_sql_syntax_and_policy(forbidden_query)


@pytest.mark.parametrize(
    "allowed_query",
    [
        "SELECT * FROM dataset",
        "SELECT region, SUM(revenue) FROM dataset GROUP BY region",
        "WITH totals AS (SELECT region, SUM(revenue) AS total FROM dataset GROUP BY region) SELECT * FROM totals",
    ],
)
def test_allows_select_and_with_queries(allowed_query):
    # Ne doit pas lever d'exception.
    validate_sql_syntax_and_policy(allowed_query)


def test_validate_against_database_rejects_unknown_table(sample_sqlite_db):
    with pytest.raises(ValueError):
        validate_against_database(
            query="SELECT * FROM une_table_qui_nexiste_pas",
            database_path=sample_sqlite_db,
            allowed_tables={"dataset"},
        )


def test_validate_against_database_accepts_known_table_and_columns(sample_sqlite_db):
    validated = validate_against_database(
        query='SELECT "region", "revenue" FROM "dataset"',
        database_path=sample_sqlite_db,
        allowed_tables={"dataset"},
    )
    assert "region" in validated
    assert "revenue" in validated
