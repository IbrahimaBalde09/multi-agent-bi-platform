"""Tests des services : cache d'analyse, filtres, messages d'erreur LLM, KPI."""

from __future__ import annotations

import time

import pandas as pd

from agents.kpi_agent import calculate_dynamic_kpis
from services import analysis
from web.filters import fmt_ms, fmt_number


def test_analysis_is_cached_until_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_csv(path, index=False)
    analysis.clear_analysis_cache()

    calls = {"n": 0}
    original = analysis.profile_dataset

    def counting(df):
        calls["n"] += 1
        return original(df)

    monkeypatch.setattr(analysis, "profile_dataset", counting)
    first = analysis.analyze_file(path)
    assert analysis.analyze_file(path) is first
    assert calls["n"] == 1

    time.sleep(0.01)
    pd.DataFrame({"a": [1, 2, 3, 4], "b": list("wxyz")}).to_csv(path, index=False)
    assert analysis.analyze_file(path).summary["row_count"] == 4
    assert calls["n"] == 2


def test_csv_reader_detects_semicolon_and_latin1(tmp_path):
    path = tmp_path / "fr.csv"
    path.write_bytes("ville;montant\nOrléans;12\nSète;7\n".encode("latin-1"))
    df = analysis.read_tabular_file(path)
    assert list(df.columns) == ["ville", "montant"]
    assert df["ville"].tolist() == ["Orléans", "Sète"]


def test_french_number_formatting():
    assert fmt_number(1234567.8) == "1,2\u202fM"
    assert fmt_number(9300) == "9\u202f300"
    assert fmt_number(12.345, 1) == "12,3"
    assert fmt_number(None) == "—"
    assert fmt_ms(1617.3) == "1,6\u202fs"
    assert fmt_ms(186) == "186\u202fms"


# ----------------------------------------------------------------- KPI
def test_revenue_column_preferred_over_unit_price():
    """Régression : sur sales.csv, « Montant total » additionnait unit_price
    (2 900) au lieu de revenue (9 300)."""
    df = pd.DataFrame({"quantity": [1, 2, 3], "unit_price": [100, 200, 300], "revenue": [100, 400, 900]})
    amount = calculate_dynamic_kpis(df)["business_metrics"]["primary_amount"]
    assert amount["column"] == "revenue"
    assert amount["value"] == 1400


def test_unit_price_alone_is_averaged_not_summed():
    df = pd.DataFrame({"unit_price": [10, 20, 30], "qty": [1, 1, 1]})
    amount = calculate_dynamic_kpis(df)["business_metrics"]["primary_amount"]
    assert amount["label"] == "Prix moyen"
    assert amount["value"] == 20


def test_short_keywords_do_not_match_unrelated_columns():
    df = pd.DataFrame({"cash_flow_id": [1, 2, 3], "category": ["a", "b", "c"]})
    assert "primary_amount" not in calculate_dynamic_kpis(df)["business_metrics"]


# --------------------------------------------------------------- LLM
def test_llm_connection_error_becomes_actionable(monkeypatch):
    import pytest

    from utils import llm_provider

    class Down:
        def invoke(self, _prompt):
            raise ConnectionError("[Errno 111] Connection refused")

    monkeypatch.setattr(llm_provider, "get_llm", lambda: Down())
    with pytest.raises(llm_provider.LLMUnavailableError, match="ollama serve"):
        llm_provider.invoke_llm("bonjour")


def test_excel_title_rows_are_skipped(tmp_path):
    """Régression : un export Excel avec titre et description au-dessus des
    en-têtes donnait des colonnes « Unnamed », toutes typées texte."""
    path = tmp_path / "export.xlsx"
    body = pd.DataFrame(
        [["order_id", "order_date", "amount"]]
        + [[f"ORD-{i}", pd.Timestamp("2025-01-01") + pd.Timedelta(days=i), 10.5 * i] for i in range(5)]
    )
    preamble = pd.DataFrame(
        [["Export ventes — confidentiel", None, None], ["Généré automatiquement", None, None]]
    )
    pd.concat([preamble, body]).to_excel(path, header=False, index=False)

    df = analysis.read_tabular_file(path)
    assert list(df.columns) == ["order_id", "order_date", "amount"]
    assert len(df) == 5
    assert pd.api.types.is_numeric_dtype(df["amount"])


def test_regular_excel_header_is_untouched(tmp_path):
    path = tmp_path / "plain.xlsx"
    pd.DataFrame({"region": ["a", "b"], "2024": [1, 2], "2025": [3, 4]}).to_excel(path, index=False)
    df = analysis.read_tabular_file(path)
    assert list(df.columns) == ["region", 2024, 2025] or list(df.columns) == ["region", "2024", "2025"]
    assert len(df) == 2


def test_question_suggestions_use_business_columns():
    from web.pages import question_suggestions

    df = pd.DataFrame(
        {
            "order_date": pd.date_range("2025-01-01", periods=40),
            "segment": ["PME", "Grand compte", "Particulier", "Public"] * 10,
            "returned": ["oui", "non"] * 20,
            "revenue": range(40),
        }
    )
    suggestions = question_suggestions(calculate_dynamic_kpis(df))
    assert suggestions[0] == "Total de revenue par segment, du plus grand au plus petit"
    assert "Évolution mensuelle de revenue" in suggestions
    assert question_suggestions(None) == []


def test_charts_plot_business_measure_not_first_numeric_column():
    """Régression : les graphiques additionnaient la 1re colonne numérique
    (souvent un âge) au lieu du chiffre d'affaires."""
    from agents.chart_agent import generate_chart_specs

    df = pd.DataFrame(
        {
            "order_date": pd.date_range("2025-01-01", periods=60),
            "age": [20 + i % 40 for i in range(60)],
            "segment": ["PME", "Public", "Particulier"] * 20,
            "revenue": [100.0 * (i % 5 + 1) for i in range(60)],
        }
    )
    titles = [c["title"] for c in generate_chart_specs(df)]
    assert "Total de revenue par segment" in titles
    assert not any("age" in t for t in titles)


def test_non_additive_measure_is_averaged():
    from agents.chart_agent import generate_chart_specs

    df = pd.DataFrame({"risk": ["bas", "moyen", "haut"] * 10, "score": [10, 20, 30] * 10})
    chart = next(c for c in generate_chart_specs(df) if c["type"] == "bar")
    assert chart["title"] == "Moyenne de score par risk"
    assert max(chart["datasets"][0]["data"]) == 30
