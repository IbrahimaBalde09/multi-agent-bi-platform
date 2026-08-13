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
