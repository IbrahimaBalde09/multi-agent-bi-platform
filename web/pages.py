"""Pages HTML de la plateforme.

Le tableau de bord fonctionne entièrement sans JavaScript (formulaires
classiques, motif Post/Redirect/Get) ; ``static/app.js`` l'améliore
progressivement en interceptant SQL, assistant IA et pipeline pour les
exécuter via l'API JSON / SSE, sans rechargement de page.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    Response,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from agents.conversation_agent import add_exchange, normalize_history
from agents.nl_sql_agent import question_to_sql
from agents.orchestrator import AGENTS, EDGES, run_pipeline
from agents.pdf_report_agent import generate_pdf_report
from agents.report_agent import generate_report
from agents.sql_agent import run_sql
from services import datasets, workspace
from services.analysis import DatasetAnalysis, analyze_file, dataframe_to_rows
from utils.llm_provider import LLMUnavailableError, check_llm, describe_provider
from web.filters import fmt_number

pages = Blueprint("pages", __name__)

SQL_MAX_ROWS = 1000


def current_analysis() -> DatasetAnalysis | None:
    path = datasets.active_path()
    if path is None:
        return None
    try:
        return analyze_file(path)
    except Exception as exception:  # noqa: BLE001
        flash(f"Le dataset actif n'a pas pu être analysé : {exception}", "danger")
        return None


def question_suggestions(kpis: dict[str, Any] | None) -> list[str]:
    """Exemples de questions adaptés au dataset : la mesure métier détectée,
    une catégorie lisible (peu de valeurs distinctes) et la colonne de date."""
    if not kpis:
        return []
    groups = kpis.get("column_groups") or {}
    amount = (kpis.get("business_metrics") or {}).get("primary_amount") or {}
    measure = amount.get("column") or next(iter(groups.get("numeric") or []), None)
    readable = sorted(
        (c for c in kpis.get("categorical_kpis") or [] if 2 <= c.get("unique_count", 0) <= 20),
        # Une catégorie à 3+ valeurs (segment, catégorie) est plus parlante
        # qu'un oui/non ; à défaut, on accepte une colonne binaire.
        key=lambda c: (c["unique_count"] < 3, c["unique_count"]),
    )
    category = readable[0]["column"] if readable else None
    date = next(iter(groups.get("dates") or []), None)

    suggestions = []
    if measure and category:
        verb = "Total" if amount.get("label") == "Montant total" else "Moyenne"
        suggestions.append(f"{verb} de {measure} par {category}, du plus grand au plus petit")
    if measure and date:
        suggestions.append(f"Évolution mensuelle de {measure}")
    if category:
        suggestions.append(f"Combien de lignes par {category} ?")
    suggestions.append("Combien de lignes contient le jeu de données ?")
    return suggestions[:3]


def _context(**overrides: Any) -> dict[str, Any]:
    state = workspace.load()
    meta = state.get("dataset") if isinstance(state.get("dataset"), dict) else None
    analysis = current_analysis() if meta else None
    original = None
    if meta and meta.get("cleaned_path") and Path(meta.get("path", "")).exists():
        try:
            original = analyze_file(Path(meta["path"]))
        except Exception:  # noqa: BLE001 - la comparaison est un complément
            original = None
    context: dict[str, Any] = {
        "dataset": meta,
        "analysis": analysis,
        "original_analysis": original,
        "suggestions": question_suggestions(analysis.kpis if analysis else None),
        "cleaning_report": state.get("cleaning_report"),
        "cleaning_options": datasets.CLEANING_OPTIONS,
        "nl_sql_history": normalize_history(state.get("nl_sql_history", [])),
        "ai_report": state.get("ai_report") or "",
        "pipeline_result": state.get("pipeline_result"),
        "agents": AGENTS,
        "edges": EDGES,
        "llm": describe_provider(),
        "llm_status": check_llm(timeout=1.0),
        "sql_query": "",
        "sql_result": None,
        "sql_error": None,
        "nl_question": "",
        "nl_result": None,
        "nl_sql_error": None,
        "report_error": None,
        "multi_agent_error": None,
        "page_error": None,
    }
    context.update(overrides)
    return context


def _result_payload(dataframe) -> dict[str, Any]:
    return {
        "columns": [str(column) for column in dataframe.columns],
        "rows": dataframe_to_rows(dataframe),
        "row_count": len(dataframe),
        "truncated": bool(dataframe.attrs.get("was_truncated", False)),
    }


# ---------------------------------------------------------------------------
# Actions du formulaire principal. Chaque action renvoie soit une Response
# (redirection PRG), soit des surcharges du contexte de rendu.
# ---------------------------------------------------------------------------
def _upload() -> Response:
    meta = datasets.import_upload(request.files.get("dataset_file"))
    flash(
        f"Dataset « {meta['original_filename']} » importé avec succès : "
        f"{fmt_number(meta['row_count'])} lignes et {fmt_number(meta['column_count'])} colonnes.",
        "success",
    )
    return redirect(url_for("pages.dashboard"))


def _clean() -> Response:
    options = {name: request.form.get(name) == "on" for name, _ in datasets.CLEANING_OPTIONS}
    report = datasets.clean_active(options)
    flash(
        f"Nettoyage terminé : {fmt_number(report['removed_duplicate_rows'])} doublons supprimés, "
        f"{fmt_number(report['final_missing_count'])} valeurs manquantes restantes.",
        "success",
    )
    return redirect(url_for("pages.dashboard"))


def _delete() -> Response:
    datasets.delete_current()
    flash("Dataset supprimé.", "success")
    return redirect(url_for("pages.dashboard"))


def _build_ai_report(meta: dict[str, Any], analysis: DatasetAnalysis) -> str:
    report = generate_report(
        summary=analysis.summary,
        profile=analysis.profile,
        kpis=analysis.kpis,
        dataset_name=meta.get("original_filename", "dataset"),
    )
    workspace.update(ai_report=report)
    return report


def _ai_report() -> dict[str, Any]:
    meta = datasets.require()
    analysis = current_analysis()
    if analysis is None:
        raise ValueError("Importez d'abord un dataset.")
    return {"ai_report": _build_ai_report(meta, analysis)}


def _pipeline() -> dict[str, Any]:
    meta = datasets.require()
    result = run_pipeline(
        database_path=meta["database_path"],
        table_name=meta.get("table_name", "dataset"),
        dataset_name=meta.get("original_filename", "dataset"),
    )
    workspace.update(pipeline_result=result)
    if result.get("errors"):
        flash("Le pipeline s'est terminé avec des avertissements, détaillés dans le rapport.", "warning")
    return {"pipeline_result": result}


def _nl_sql() -> dict[str, Any]:
    meta = datasets.require()
    question = request.form.get("nl_question", "").strip()
    if not question:
        raise ValueError("Saisissez une question.")
    history = normalize_history(workspace.get("nl_sql_history", []))
    sql = question_to_sql(
        question=question,
        database_path=meta["database_path"],
        table_name=meta.get("table_name", "dataset"),
        conversation_history=history,
    )
    result = run_sql(sql, meta["database_path"], max_rows=SQL_MAX_ROWS)
    workspace.update(nl_sql_history=add_exchange(history, question=question, sql=sql))
    return {"nl_question": question, "nl_result": {"sql": sql, **_result_payload(result)}}


def _reset_nl_sql() -> Response:
    workspace.update(nl_sql_history=None)
    flash("Mémoire de l'assistant effacée.", "success")
    return redirect(url_for("pages.dashboard") + "#ask")


def _sql() -> dict[str, Any]:
    meta = datasets.require()
    query = request.form.get("sql_query", "").strip()
    if not query:
        raise ValueError("Saisissez une requête SQL.")
    result = run_sql(query, meta["database_path"], max_rows=SQL_MAX_ROWS)
    return {"sql_query": query, "sql_result": _result_payload(result)}


ACTIONS: dict[str, tuple[Callable[[], Any], str | None]] = {
    # action -> (handler, clé de contexte où afficher l'erreur ; None = flash)
    "upload_dataset": (_upload, None),
    "clean_dataset": (_clean, None),
    "delete_dataset": (_delete, None),
    "generate_ai_report": (_ai_report, "report_error"),
    "generate_multi_agent_report": (_pipeline, "multi_agent_error"),
    "run_nl_sql": (_nl_sql, "nl_sql_error"),
    "reset_nl_sql": (_reset_nl_sql, None),
    "run_sql": (_sql, "sql_error"),
}


@pages.route("/", methods=["GET", "POST"])
def dashboard():
    if request.method == "GET":
        return render_template("dashboard.html", **_context())

    action = request.form.get("action", "").strip()
    handler, error_key = ACTIONS.get(action, (None, None))
    if handler is None:
        flash("Action inconnue.", "danger")
        return redirect(url_for("pages.dashboard"))

    try:
        outcome = handler()
    except Exception as exception:  # noqa: BLE001 - affiché à l'utilisateur
        if error_key is None:
            flash(str(exception), "danger")
            return redirect(url_for("pages.dashboard"))
        extra = {"sql_query": request.form.get("sql_query", "").strip()} if action == "run_sql" else {}
        if action == "run_nl_sql":
            extra = {"nl_question": request.form.get("nl_question", "").strip()}
        return render_template("dashboard.html", **_context(**{error_key: str(exception)}, **extra))

    if isinstance(outcome, Response):
        return outcome
    return render_template("dashboard.html", **_context(**outcome))


@pages.route("/download/cleaned-dataset")
def download_cleaned_dataset():
    meta = datasets.metadata()
    cleaned_path = Path(meta["cleaned_path"]) if meta and meta.get("cleaned_path") else None
    if cleaned_path is None or not cleaned_path.exists():
        flash("Aucun dataset nettoyé à télécharger.", "warning")
        return redirect(url_for("pages.dashboard"))
    return send_file(cleaned_path, as_attachment=True, download_name=cleaned_path.name)


@pages.route("/download/active-dataset")
def download_active_dataset():
    path = datasets.active_path()
    if path is None:
        flash("Aucun dataset actif.", "danger")
        return redirect(url_for("pages.dashboard"))
    return send_file(path, as_attachment=True, download_name=path.name)


@pages.route("/download/ai-report", methods=["POST"])
def download_ai_report():
    meta = datasets.metadata()
    analysis = current_analysis() if meta else None
    if not meta or analysis is None:
        flash("Aucun dataset actif.", "danger")
        return redirect(url_for("pages.dashboard"))

    try:
        # Réutilise le rapport déjà affiché plutôt que de relancer le LLM. Si
        # le modèle est injoignable, le PDF reste utile : profil et KPI ne
        # dépendent pas de lui.
        report = workspace.get("ai_report")
        if not report:
            try:
                report = _build_ai_report(meta, analysis)
            except LLMUnavailableError as exception:
                report = f"Synthèse rédigée indisponible : {exception}"
        pdf_path = generate_pdf_report(
            summary=analysis.summary,
            profile=analysis.profile,
            kpis=analysis.kpis,
            ai_report=report,
            dataset_name=meta.get("original_filename", "dataset"),
        )
        return send_file(pdf_path, as_attachment=True, download_name=pdf_path.name)
    except Exception as exception:  # noqa: BLE001
        flash(f"Impossible de générer le PDF : {exception}", "danger")
        return redirect(url_for("pages.dashboard"))


@pages.route("/upload")
def upload_redirect():
    return redirect(url_for("pages.dashboard"))


@pages.app_errorhandler(413)
def file_too_large(_error):
    return (
        render_template(
            "dashboard.html",
            **_context(page_error="Fichier trop volumineux : la taille maximale est de 50 Mo."),
        ),
        413,
    )


@pages.app_errorhandler(400)
def bad_request(error):
    if request.path.startswith("/api/"):
        return {"error": getattr(error, "description", "Requête invalide.")}, 400
    return (
        render_template(
            "dashboard.html",
            **_context(page_error=getattr(error, "description", "Requête invalide.")),
        ),
        400,
    )
