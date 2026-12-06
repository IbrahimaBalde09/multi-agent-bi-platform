"""Tests de agents.pdf_report_agent : rendu Markdown-léger et génération PDF.

Couvre en particulier la régression corrigée : le texte du LLM contenant
###, ** ou des listes numérotées/à puces ne doit plus apparaître tel quel
(symboles bruts) dans le PDF généré.
"""

from __future__ import annotations

from agents.pdf_report_agent import (
    _build_styles,
    _inline_markdown_to_reportlab,
    _render_markdown_block,
)


def test_inline_markdown_bold_is_converted_to_reportlab_tags():
    result = _inline_markdown_to_reportlab("Ceci est **important** à retenir.")
    assert "<b>important</b>" in result
    assert "**" not in result


def test_inline_markdown_italic_is_converted_to_reportlab_tags():
    result = _inline_markdown_to_reportlab("Ceci est *souligné* dans le texte.")
    assert "<i>souligné</i>" in result


def test_render_markdown_block_converts_headings_without_raw_hashes():
    styles = _build_styles()
    flowables = _render_markdown_block("### Résumé exécutif\nTexte du paragraphe.", styles)
    rendered_text = " ".join(getattr(f, "text", "") for f in flowables)
    assert "###" not in rendered_text
    assert "Résumé exécutif" in rendered_text


def test_render_markdown_block_handles_numbered_list():
    styles = _build_styles()
    text = "1. **Premier point** : détail.\n2. **Second point** : détail."
    flowables = _render_markdown_block(text, styles)
    # Une ListFlowable doit avoir été produite (pas de simples paragraphes "1. ...")
    assert any(type(f).__name__ == "ListFlowable" for f in flowables)


def test_generate_pdf_report_creates_a_real_pdf_file(tmp_path, monkeypatch):
    import agents.pdf_report_agent as pdf_module

    monkeypatch.setattr(pdf_module, "REPORTS_DIR", tmp_path)

    ai_report = "### Résumé exécutif\nTexte avec **gras** et une liste :\n1. Un point.\n2. Un autre point."
    summary = {
        "row_count": 100,
        "column_count": 5,
        "missing_count": 0,
        "missing_percentage": 0,
        "duplicate_count": 0,
        "duplicate_percentage": 0,
    }
    profile = {"quality_score": 99, "outlier_count": 0, "empty_columns": [], "constant_columns": []}
    kpis = {"numeric_kpis": [{"column": "revenue", "sum": 1000, "mean": 100, "minimum": 10, "maximum": 500}]}

    path = pdf_module.generate_pdf_report(summary, profile, kpis, ai_report, dataset_name="test.csv")

    assert path.exists()
    assert path.suffix == ".pdf"
    assert path.stat().st_size > 1000  # un PDF vide/cassé ferait quelques dizaines d'octets
