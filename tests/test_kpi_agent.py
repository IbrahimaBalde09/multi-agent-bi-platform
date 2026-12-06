"""Tests de agents.kpi_agent, en particulier la détection de colonnes.

Ces tests couvrent notamment un bug réel corrigé pendant cette passe :
une colonne de date ou une métrique numérique quasi-unique (ex. une ligne
par jour) était auparavant classée à tort comme "identifiant", ce qui la
rendait invisible pour le calcul des KPI, la détection d'anomalies et les
prévisions.
"""

from __future__ import annotations

import pandas as pd

from agents.kpi_agent import calculate_dynamic_kpis, detect_column_groups


def test_detect_column_groups_classifies_unique_date_as_date(sample_dataframe):
    groups = detect_column_groups(sample_dataframe)
    assert "date" in groups["dates"]
    assert "date" not in groups["identifiers"]


def test_detect_column_groups_classifies_high_cardinality_metric_as_numeric(
    sample_dataframe,
):
    groups = detect_column_groups(sample_dataframe)
    assert "revenue" in groups["numeric"]
    assert "revenue" not in groups["identifiers"]


def test_detect_column_groups_still_flags_named_identifiers_as_identifiers():
    dataframe = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "revenue": [10, 20, 30, 40, 50],
        }
    )
    groups = detect_column_groups(dataframe)
    assert "customer_id" in groups["identifiers"]


def test_detect_column_groups_still_flags_high_cardinality_text_as_identifier():
    dataframe = pd.DataFrame(
        {
            "reference": [f"REF-{i:04d}" for i in range(50)],
            "quantity": list(range(50)),
        }
    )
    groups = detect_column_groups(dataframe)
    assert "reference" in groups["identifiers"]


def test_calculate_dynamic_kpis_on_empty_dataframe_raises():
    import pytest

    with pytest.raises(ValueError):
        calculate_dynamic_kpis(None)


def test_calculate_dynamic_kpis_overview_matches_dataframe_shape(sample_dataframe):
    kpis = calculate_dynamic_kpis(sample_dataframe)
    assert kpis["overview"]["row_count"] == len(sample_dataframe)
    assert kpis["overview"]["column_count"] == sample_dataframe.shape[1]
    assert kpis["overview"]["missing_count"] == 0


def test_duration_columns_are_not_dates():
    """« delivery_days » contient « day » mais compte des jours : c'est une
    mesure numérique, pas une date."""
    import pandas as pd

    from agents.kpi_agent import calculate_dynamic_kpis

    df = pd.DataFrame(
        {
            "order_date": pd.date_range("2025-01-01", periods=30),
            "delivery_days": [i % 9 + 1 for i in range(30)],
        }
    )
    groups = calculate_dynamic_kpis(df)["column_groups"]
    assert groups["dates"] == ["order_date"]
    assert "delivery_days" in groups["numeric"]
