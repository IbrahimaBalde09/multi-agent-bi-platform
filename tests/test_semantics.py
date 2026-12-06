"""Régressions relevées sur le jeu « dataset_sante_france » (5 500 patients)."""

from __future__ import annotations

import pandas as pd
import pytest

from agents.chart_agent import generate_chart_specs
from agents.data_profiler_agent import profile_dataset
from agents.forecast_agent import forecast_metric
from agents.kpi_agent import calculate_dynamic_kpis
from agents.semantics import is_additive_name, is_identifier_name, is_person_name, name_tokens
from agents.timeseries import monthly_series


@pytest.mark.parametrize(
    ("name", "tokens"),
    [
        ("revenu_mensuel_euros", ["revenu", "mensuel", "euros"]),
        ("unitPrice", ["unit", "price"]),
        ("Chiffre d'affaires (€)", ["chiffre", "d", "affaires"]),
        ("Prénom", ["prenom"]),
    ],
)
def test_name_tokens(name, tokens):
    assert name_tokens(name) == tokens


def test_whole_words_not_substrings():
    assert is_identifier_name("id_patient")
    assert is_identifier_name("customerId")
    assert not is_identifier_name("liquidite")
    assert not is_identifier_name("humidite")
    assert is_person_name("nom")
    assert not is_person_name("nombre_medicaments")
    assert not is_person_name("economie")


def test_additivity():
    assert is_additive_name("revenue")
    assert is_additive_name("montant_total")
    assert not is_additive_name("revenu_mensuel_euros")
    assert not is_additive_name("unit_price")
    assert not is_additive_name("age")


@pytest.fixture
def patients() -> pd.DataFrame:
    n = 300
    return pd.DataFrame(
        {
            "id_patient": [f"PAT{i}" for i in range(n)],
            "nom": ["Martin", "Bernard", "Petit"] * 100,
            "nombre_medicaments": [i % 5 for i in range(n)],
            "fumeur": ["Oui", "Non", "Ancien"] * 100,
            "revenu_mensuel_euros": [2000 + (i % 7) * 100 for i in range(n)],
            # Du 15 janvier au 10 novembre : premier et dernier mois incomplets.
            "date_consultation": pd.date_range("2025-01-15", periods=n, freq="D"),
        }
    )


def test_monthly_income_is_averaged_not_summed(patients):
    """Avant : « Montant total 12,2 M » = somme des revenus mensuels de 5 500 patients."""
    amount = calculate_dynamic_kpis(patients)["business_metrics"]["primary_amount"]
    assert amount["label"] == "Valeur moyenne"
    assert 2000 <= amount["value"] <= 2600


def test_profiler_types_by_whole_words(patients):
    types = {c["name"]: c["semantic_type"] for c in profile_dataset(patients)["columns"]}
    assert types["id_patient"] == "identifiant/texte"
    assert types["nom"] == "texte"
    assert types["nombre_medicaments"] != "identifiant/texte"


def test_charts_and_forecast_use_the_same_average_measure(patients):
    titles = [c["title"] for c in generate_chart_specs(patients)]
    assert "Moyenne mensuelle de revenu_mensuel_euros" in titles
    forecast = forecast_metric(patients)
    assert forecast["metric"] == "revenu_mensuel_euros"
    assert forecast["aggregation"] == "moyenne"
    assert 1900 < forecast["prediction"] < 2700


def test_partial_edge_months_are_dropped_for_sums():
    """Avant : un export arrêté le 3 du mois faisait plonger la courbe en fin de série."""
    df = pd.DataFrame({"date": pd.date_range("2025-01-15", "2025-08-03", freq="D"), "revenue": 100.0})
    series = monthly_series(df, "date", "revenue", additive=True)
    assert series.dropped == ["2025-01", "2025-08"]
    assert series.frame["period"].tolist() == [
        "2025-02",
        "2025-03",
        "2025-04",
        "2025-05",
        "2025-06",
        "2025-07",
    ]

    averaged = monthly_series(df, "date", "revenue", additive=False)
    assert averaged.aggregation == "moyenne"
    assert averaged.dropped == ["2025-01", "2025-08"]
    assert set(averaged.frame["value"]) == {100.0}


def test_forecast_no_longer_reports_fake_drop():
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", "2025-09-02", freq="D")})
    df["revenue"] = 100.0 + df.index * 0.5  # hausse régulière
    forecast = forecast_metric(df)
    assert forecast["trend"] == "hausse"
    assert forecast["excluded_partial_periods"] == ["2025-09"]
