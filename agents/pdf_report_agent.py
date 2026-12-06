"""Génération du rapport BI en PDF (reportlab).

Deux points travaillés spécifiquement dans cette version :

1. Rendu Markdown-léger : le texte produit par le LLM (report_agent.py) peut
   contenir des titres (#, ##, ###), du gras (**texte**) et des listes
   numérotées ou à puces, même si le prompt lui demande de ne pas en
   utiliser (les LLM ne suivent pas toujours cette consigne à la lettre).
   _render_markdown_block() convertit cette syntaxe en mise en forme
   reportlab réelle, plutôt que de l'afficher telle quelle comme du texte
   brut (ce qui donnait auparavant des lignes du type "### Résumé exécutif"
   ou "**Recommandation**" affichées littéralement dans le PDF).

2. Identité visuelle cohérente avec le dashboard web (palette violet/indigo
   + fond sombre côté dashboard, ici transposée en version imprimable claire
   avec bandeau d'en-tête coloré, pied de page avec numérotation, et
   tableaux mieux hiérarchisés visuellement).
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Palette reprise du dashboard web (static/dashboard.css) pour une identité
# visuelle cohérente entre l'application et le document exporté.
COLOR_PRIMARY = colors.HexColor("#4c2ec7")  # violet foncé (accent dashboard)
COLOR_PRIMARY_LIGHT = colors.HexColor("#efeafd")
COLOR_TEXT = colors.HexColor("#1a1f2e")
COLOR_MUTED = colors.HexColor("#5b6478")
COLOR_BORDER = colors.HexColor("#dfe3ec")
COLOR_TABLE_ALT_ROW = colors.HexColor("#f7f8fc")
COLOR_HEADER_BG = colors.HexColor("#1e1b3a")


def _escape(value: Any) -> str:
    text = str(value if value is not None else "N/A")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _inline_markdown_to_reportlab(text: str) -> str:
    """Convertit le gras/italique Markdown en balises reportlab (<b>, <i>).

    Appliqué APRÈS _escape() : le texte passé ici est déjà échappé HTML,
    donc les balises <b>/<i> insérées ensuite sont bien les seules
    balises actives interprétées par reportlab.
    """
    # **gras** ou __gras__
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    # *italique* ou _italique_ (après le gras, pour ne pas les confondre)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    return text


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_NUMBERED_RE = re.compile(r"^(\d+)[.)]\s+(.*)$")
_BULLET_RE = re.compile(r"^[-*•]\s+(.*)$")


def _render_markdown_block(raw_text: str, styles: dict) -> list:
    """Convertit un texte Markdown-léger en flowables reportlab.

    Gère : titres (#, ##, ###), listes numérotées, listes à puces,
    paragraphes normaux, gras/italique inline. Suffisant pour le texte
    structuré produit par report_agent.py sans dépendance supplémentaire.
    """
    flowables: list = []
    bullet_items: list[str] = []
    numbered_items: list[str] = []

    def flush_bullets():
        if bullet_items:
            flowables.append(
                ListFlowable(
                    [ListItem(Paragraph(item, styles["BodyBI"])) for item in bullet_items],
                    bulletType="bullet",
                    start="circle",
                    leftIndent=14,
                    bulletFontSize=6,
                    spaceBefore=2,
                    spaceAfter=6,
                )
            )
            bullet_items.clear()

    def flush_numbered():
        if numbered_items:
            flowables.append(
                ListFlowable(
                    [ListItem(Paragraph(item, styles["BodyBI"])) for item in numbered_items],
                    bulletType="1",
                    leftIndent=14,
                    spaceBefore=2,
                    spaceAfter=6,
                )
            )
            numbered_items.clear()

    for raw_line in str(raw_text or "").split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        heading_match = _HEADING_RE.match(line)
        bullet_match = _BULLET_RE.match(line)
        numbered_match = _NUMBERED_RE.match(line)

        if heading_match:
            flush_bullets()
            flush_numbered()
            level = len(heading_match.group(1))
            content = _inline_markdown_to_reportlab(_escape(heading_match.group(2)))
            style_name = "SubHeading1" if level <= 2 else "SubHeading2"
            flowables.append(Paragraph(content, styles[style_name]))
            continue

        if bullet_match:
            flush_numbered()
            bullet_items.append(_inline_markdown_to_reportlab(_escape(bullet_match.group(1))))
            continue

        if numbered_match:
            flush_bullets()
            numbered_items.append(_inline_markdown_to_reportlab(_escape(numbered_match.group(2))))
            continue

        flush_bullets()
        flush_numbered()
        content = _inline_markdown_to_reportlab(_escape(line))
        flowables.append(Paragraph(content, styles["BodyBI"]))

    flush_bullets()
    flush_numbered()
    return flowables


def _build_styles():
    base = getSampleStyleSheet()

    base.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=base["Title"],
            alignment=TA_CENTER,
            textColor=colors.white,
            fontSize=22,
            leading=26,
            spaceAfter=4,
        )
    )
    base.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=base["Normal"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#c9c3f5"),
            fontSize=10.5,
            leading=14,
        )
    )
    base.add(
        ParagraphStyle(
            name="Section",
            parent=base["Heading2"],
            textColor=COLOR_PRIMARY,
            fontSize=14,
            leading=18,
            spaceBefore=18,
            spaceAfter=10,
            borderPadding=0,
        )
    )
    base.add(
        ParagraphStyle(
            name="SubHeading1",
            parent=base["Heading3"],
            textColor=COLOR_TEXT,
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            spaceBefore=10,
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            name="SubHeading2",
            parent=base["Heading4"],
            textColor=COLOR_MUTED,
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            spaceBefore=8,
            spaceAfter=4,
        )
    )
    base.add(
        ParagraphStyle(
            name="BodyBI",
            parent=base["BodyText"],
            textColor=COLOR_TEXT,
            fontSize=10,
            leading=15,
            spaceAfter=6,
            alignment=TA_LEFT,
        )
    )
    base.add(
        ParagraphStyle(
            name="MetaInfo",
            parent=base["Normal"],
            textColor=COLOR_MUTED,
            fontSize=9,
            leading=13,
        )
    )
    base.add(
        ParagraphStyle(
            name="CalloutValue",
            parent=base["Normal"],
            textColor=COLOR_PRIMARY,
            fontSize=17,
            leading=20,
            fontName="Helvetica-Bold",
            alignment=TA_CENTER,
        )
    )
    base.add(
        ParagraphStyle(
            name="CalloutLabel",
            parent=base["Normal"],
            textColor=COLOR_MUTED,
            fontSize=8,
            leading=11,
            alignment=TA_CENTER,
        )
    )
    return base


def _header_footer(canvas, document):
    canvas.saveState()

    # Pied de page : numéro de page + mention de génération automatique
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(COLOR_MUTED)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Généré automatiquement — Multi-Agent BI Platform")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {document.page}")
    canvas.setStrokeColor(COLOR_BORDER)
    canvas.line(1.8 * cm, 1.4 * cm, A4[0] - 1.8 * cm, 1.4 * cm)

    canvas.restoreState()


def _table_style(header_bg=COLOR_HEADER_BG) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9.5),
            ("FONTSIZE", (0, 1), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_TABLE_ALT_ROW]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ]
    )


def generate_pdf_report(
    summary: dict[str, Any],
    profile: dict[str, Any] | None,
    kpis: dict[str, Any] | None,
    ai_report: str,
    dataset_name: str = "dataset",
) -> Path:
    """Crée un PDF professionnel à partir du dataset actif et du rapport IA."""
    filename = f"bi_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    filepath = REPORTS_DIR / filename

    styles = _build_styles()

    document = SimpleDocTemplate(
        str(filepath),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.2 * cm,
        bottomMargin=2.0 * cm,
        title=f"Rapport BI — {dataset_name}",
        author="Multi-Agent BI Platform",
    )

    story: list = []

    # --- Bandeau d'en-tête coloré ---
    header_table = Table(
        [
            [Paragraph("Rapport Business Intelligence", styles["ReportTitle"])],
            [
                Paragraph(
                    f"Dataset « {_escape(dataset_name)} » · "
                    f"généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}",
                    styles["ReportSubtitle"],
                )
            ],
        ],
        colWidths=[document.width],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_HEADER_BG),
                ("TOPPADDING", (0, 0), (-1, 0), 22),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 20),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 18))

    # --- Chiffres clés en encarts (au lieu d'un simple tableau texte) ---
    quality_score = (profile or {}).get("quality_score", "—")
    callout_data = [
        [
            Paragraph(_escape(summary.get("row_count", "—")), styles["CalloutValue"]),
            Paragraph(_escape(summary.get("column_count", "—")), styles["CalloutValue"]),
            Paragraph(f"{_escape(summary.get('missing_percentage', 0))} %", styles["CalloutValue"]),
            Paragraph(f"{_escape(quality_score)}", styles["CalloutValue"]),
        ],
        [
            Paragraph("Lignes", styles["CalloutLabel"]),
            Paragraph("Colonnes", styles["CalloutLabel"]),
            Paragraph("Valeurs manquantes", styles["CalloutLabel"]),
            Paragraph("Score de qualité", styles["CalloutLabel"]),
        ],
    ]
    callout_width = document.width / 4
    callout_table = Table(callout_data, colWidths=[callout_width] * 4)
    callout_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_PRIMARY_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.75, colors.white),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 0),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 14),
            ]
        )
    )
    story.append(callout_table)
    story.append(Spacer(1, 20))

    # --- 1. Vue d'ensemble ---
    story.append(Paragraph("1. Vue d'ensemble", styles["Section"]))
    overview_rows = [
        ["Indicateur", "Valeur"],
        ["Nombre de lignes", _escape(summary.get("row_count"))],
        ["Nombre de colonnes", _escape(summary.get("column_count"))],
        ["Valeurs manquantes", _escape(summary.get("missing_count"))],
        ["Taux de valeurs manquantes", f"{_escape(summary.get('missing_percentage'))} %"],
        ["Doublons", _escape(summary.get("duplicate_count"))],
        ["Taux de doublons", f"{_escape(summary.get('duplicate_percentage'))} %"],
    ]
    overview_table = Table(
        overview_rows, colWidths=[document.width * 0.55, document.width * 0.45], repeatRows=1
    )
    overview_table.setStyle(_table_style())
    story.append(overview_table)

    # --- 2. Qualité des données ---
    if profile:
        story.append(Paragraph("2. Qualité des données", styles["Section"]))
        quality_rows = [
            ["Indicateur", "Valeur"],
            ["Score de qualité", _escape(profile.get("quality_score", "N/A"))],
            ["Valeurs aberrantes détectées", _escape(profile.get("outlier_count", 0))],
            ["Colonnes vides", _escape(len(profile.get("empty_columns", [])))],
            ["Colonnes constantes", _escape(len(profile.get("constant_columns", [])))],
        ]
        quality_table = Table(
            quality_rows, colWidths=[document.width * 0.55, document.width * 0.45], repeatRows=1
        )
        quality_table.setStyle(_table_style())
        story.append(quality_table)

    # --- 3. Analyse IA (rendu Markdown -> reportlab) ---
    story.append(Paragraph("3. Analyse IA", styles["Section"]))
    story.append(HRFlowable(width="100%", thickness=0.5, color=COLOR_BORDER, spaceAfter=10))
    story.extend(_render_markdown_block(ai_report or "Aucune analyse disponible.", styles))

    # --- 4. Principaux KPI numériques ---
    numeric_kpis = (kpis or {}).get("numeric_kpis", [])
    if numeric_kpis:
        story.append(PageBreak())
        story.append(Paragraph("4. Principaux KPI numériques", styles["Section"]))
        rows = [["Colonne", "Somme", "Moyenne", "Minimum", "Maximum"]]
        for item in numeric_kpis[:12]:
            rows.append(
                [
                    _escape(item.get("column")),
                    _escape(item.get("sum")),
                    _escape(item.get("mean")),
                    _escape(item.get("minimum")),
                    _escape(item.get("maximum")),
                ]
            )
        kpi_table = Table(
            rows, repeatRows=1, colWidths=[document.width * w for w in (0.28, 0.18, 0.18, 0.18, 0.18)]
        )
        kpi_table.setStyle(_table_style())
        story.append(kpi_table)

    document.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return filepath
