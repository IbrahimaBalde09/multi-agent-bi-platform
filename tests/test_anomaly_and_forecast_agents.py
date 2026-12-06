"""Tests des agents génériques d'anomalies et de prévision.

Contrairement à l'ancienne version (voir legacy/agents/), ces agents ne
doivent dépendre d'aucun fichier de données figé et doivent fonctionner sur
n'importe quel dataset présentant les colonnes adéquates.
"""

from __future__ import annotations

import pandas as pd

from agents.anomaly_agent import detect_anomalies
from agents.forecast_agent import forecast_metric


def test_detect_anomalies_applicable_on_sufficient_data(sample_dataframe):
    result = detect_anomalies(sample_dataframe)
    assert result["applicable"] is True
    assert result["anomaly_count"] >= 0
    assert set(result["features_used"]).issubset({"revenue", "quantity"})


def test_detect_anomalies_not_applicable_on_tiny_dataset():
    tiny = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    result = detect_anomalies(tiny)
    assert result["applicable"] is False
    assert result["anomaly_count"] == 0


def test_detect_anomalies_handles_empty_dataframe():
    result = detect_anomalies(pd.DataFrame())
    assert result["applicable"] is False
    assert result["anomalies"] == []


def test_forecast_metric_applicable_with_date_and_numeric_columns(sample_dataframe):
    result = forecast_metric(sample_dataframe)
    assert result["applicable"] is True
    assert result["metric"] in {"revenue", "quantity"}
    assert isinstance(result["prediction"], float)
    assert result["trend"] in {"hausse", "baisse"}


def test_forecast_metric_not_applicable_without_date_column():
    no_date = pd.DataFrame({"revenue": range(20), "quantity": range(20)})
    result = forecast_metric(no_date)
    assert result["applicable"] is False
    assert result["prediction"] is None


def test_forecast_metric_respects_explicit_metric_choice(sample_dataframe):
    result = forecast_metric(sample_dataframe, metric="quantity")
    assert result["metric"] == "quantity"


def test_clean_data_yields_no_anomaly():
    """Régression : contamination=0.1 signalait toujours 10 % des lignes,
    même sur des données parfaitement saines."""
    import numpy as np

    rng = np.random.default_rng(0)
    clean = pd.DataFrame(
        {"a": rng.normal(100, 10, 3000), "b": rng.normal(50, 5, 3000), "c": rng.normal(0, 1, 3000)}
    )
    assert detect_anomalies(clean)["anomaly_count"] == 0


def test_injected_anomalies_are_found_and_explained():
    import numpy as np

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"revenue": rng.normal(1000, 100, 2000), "quantity": rng.normal(5, 1, 2000)})
    df.loc[[10, 20, 30], "revenue"] = 150_000
    result = detect_anomalies(df)

    # Les 3 lignes injectées, et pas d'inflation (l'ancien réglage en aurait signalé 200).
    assert 3 <= result["anomaly_count"] <= 5
    explained = {a["row"] for a in result["anomalies"] if a["reasons"]}
    assert explained == {11, 21, 31}
    reason = result["anomalies"][0]["reasons"][0]
    assert reason["column"] == "revenue"
    assert reason["value"] == 150_000
    assert result["by_column"] == {"revenue": 3}


def test_identifier_columns_are_not_analysed():
    df = pd.DataFrame({"id_client": range(100), "revenue": [100.0] * 99 + [9_999.0], "qty": list(range(100))})
    result = detect_anomalies(df)
    assert "id_client" not in result["features_used"]


def test_explicit_contamination_keeps_legacy_mode(sample_dataframe):
    result = detect_anomalies(sample_dataframe, contamination=0.1)
    assert result["anomaly_count"] == 6
    assert "proportion imposée" in result["method"]
