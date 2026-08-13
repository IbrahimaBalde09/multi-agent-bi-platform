from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
from werkzeug.utils import secure_filename

from agents.data_cleaner_agent import clean_dataset, save_cleaned_dataset
from agents.chart_agent import generate_chart_specs
from agents.conversation_agent import add_exchange, normalize_history
from agents.data_profiler_agent import profile_dataset
from agents.kpi_agent import calculate_dynamic_kpis
from agents.nl_sql_agent import question_to_sql
from agents.orchestrator import run_pipeline
from agents.pdf_report_agent import generate_pdf_report
from agents.report_agent import generate_report
from agents.sql_agent import run_sql
from services.dataset_service import create_dataset_database, delete_dataset_database
from utils.config import config

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
CLEANED_DATA_DIR = BASE_DIR / "cleaned_data"
DATASETS_DIR = BASE_DIR / "dataset_databases"
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

for directory in (UPLOAD_DIR, CLEANED_DATA_DIR, DATASETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config.update(
    SECRET_KEY=config.secret_key,
    MAX_CONTENT_LENGTH=config.max_content_length,
    UPLOAD_FOLDER=str(UPLOAD_DIR),
)


def allowed_file(filename: str) -> bool:
    return bool(filename) and Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def read_tabular_file(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        attempts = [
            {"encoding": "utf-8-sig", "sep": None, "engine": "python"},
            {"encoding": "utf-8", "sep": None, "engine": "python"},
            {"encoding": "latin-1", "sep": None, "engine": "python"},
            {"encoding": "utf-8-sig", "sep": ";"},
            {"encoding": "latin-1", "sep": ";"},
            {"encoding": "utf-8-sig", "sep": ","},
        ]
        last_exception: Exception | None = None
        for options in attempts:
            try:
                dataframe = pd.read_csv(file_path, **options)
                if dataframe.shape[1] > 0:
                    return dataframe
            except Exception as exception:
                last_exception = exception
        raise ValueError(
            "Impossible de lire le fichier CSV."
            + (f" Détail : {last_exception}" if last_exception else "")
        )

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError("Format non pris en charge. Utilisez CSV, XLSX ou XLS.")


def build_dataset_summary(dataframe: pd.DataFrame) -> dict[str, Any]:
    row_count, column_count = map(int, dataframe.shape)
    missing_count = int(dataframe.isna().sum().sum())
    duplicate_count = int(dataframe.duplicated().sum())
    total_cells = row_count * column_count

    return {
        "row_count": row_count,
        "column_count": column_count,
        "missing_count": missing_count,
        "missing_percentage": round(missing_count / total_cells * 100, 2) if total_cells else 0,
        "duplicate_count": duplicate_count,
        "duplicate_percentage": round(duplicate_count / row_count * 100, 2) if row_count else 0,
        "columns": [str(column) for column in dataframe.columns],
    }


def build_preview(dataframe: pd.DataFrame, max_rows: int = 20) -> dict[str, Any]:
    preview = dataframe.head(max_rows).copy().where(pd.notna(dataframe.head(max_rows)), None)
    return {
        "columns": [str(column) for column in preview.columns],
        "rows": preview.astype(object).values.tolist(),
    }


def generate_unique_stem(original_filename: str) -> str:
    safe_name = secure_filename(original_filename)
    stem = Path(safe_name).stem or "dataset"
    return f"{stem}_{uuid.uuid4().hex[:10]}"


def reset_nl_sql_conversation() -> None:
    session.pop("nl_sql_history", None)
    session.modified = True


def get_uploaded_dataset_metadata() -> dict[str, Any] | None:
    metadata = session.get("uploaded_dataset")
    return metadata if isinstance(metadata, dict) else None


def get_active_dataset_path() -> Path | None:
    metadata = get_uploaded_dataset_metadata()
    if not metadata:
        return None

    for key in ("cleaned_path", "path"):
        value = metadata.get(key)
        if value:
            path = Path(value)
            if path.exists():
                return path
    return None


def load_active_dataframe() -> pd.DataFrame | None:
    path = get_active_dataset_path()
    return read_tabular_file(path) if path else None


def safe_delete_file(path_value: str | None) -> None:
    if not path_value:
        return
    try:
        path = Path(path_value)
        if path.exists() and path.is_file():
            path.unlink()
    except OSError:
        pass


def delete_current_dataset_files() -> None:
    metadata = get_uploaded_dataset_metadata()
    if not metadata:
        return

    safe_delete_file(metadata.get("path"))
    safe_delete_file(metadata.get("cleaned_path"))

    database_path = metadata.get("database_path")
    if database_path:
        try:
            delete_dataset_database(Path(database_path))
        except OSError:
            pass


def synchronize_dataset_database(dataframe: pd.DataFrame, database_path: Path) -> dict[str, Any]:
    return create_dataset_database(
        dataframe=dataframe,
        database_path=database_path,
        table_name="dataset",
    )


def persist_uploaded_dataset(
    dataframe: pd.DataFrame,
    file_path: Path,
    original_filename: str,
) -> dict[str, Any]:
    database_path = DATASETS_DIR / f"{file_path.stem}.sqlite"
    database_metadata = synchronize_dataset_database(dataframe, database_path)

    metadata = {
        "original_filename": original_filename,
        "filename": file_path.name,
        "path": str(file_path),
        "cleaned_path": None,
        "database_path": str(database_path),
        "table_name": database_metadata["table_name"],
        "row_count": int(dataframe.shape[0]),
        "column_count": int(dataframe.shape[1]),
        "columns": [str(column) for column in dataframe.columns],
        "sql_columns": database_metadata["columns"],
        "column_mapping": database_metadata["column_mapping"],
        "is_cleaned": False,
    }

    session["uploaded_dataset"] = metadata
    session.modified = True
    return metadata


@app.route("/", methods=["GET", "POST"])
def dashboard():
    upload_summary = None
    upload_preview = None
    data_profile = None
    dynamic_kpis = None
    chart_specs = []
    ai_report = ""
    report_error = None
    cleaning_report = session.get("cleaning_report")
    sql_query = ""
    sql_result = None
    sql_columns = None
    sql_error = None

    multi_agent_result = None
    multi_agent_error = None

    nl_question = ""
    generated_sql = ""
    nl_sql_result = None
    nl_sql_columns = None
    nl_sql_error = None

    metadata = get_uploaded_dataset_metadata()
    dataframe = load_active_dataframe()

    if dataframe is not None:
        try:
            upload_summary = build_dataset_summary(dataframe)
            upload_preview = build_preview(dataframe)
            data_profile = profile_dataset(dataframe)
            dynamic_kpis = calculate_dynamic_kpis(dataframe)
            chart_specs = generate_chart_specs(dataframe)
        except Exception as exception:
            flash(f"Le dataset actif n'a pas pu être analysé : {exception}", "danger")

    if request.method == "POST":
        action = request.form.get("action", "").strip()

        try:
            if action == "upload_dataset":
                uploaded_file = request.files.get("dataset_file")
                if uploaded_file is None or not uploaded_file.filename:
                    raise ValueError("Sélectionnez un fichier à importer.")

                original_filename = uploaded_file.filename
                if not allowed_file(original_filename):
                    raise ValueError("Format invalide. Utilisez CSV, XLSX ou XLS.")

                delete_current_dataset_files()
                reset_nl_sql_conversation()

                unique_stem = generate_unique_stem(original_filename)
                extension = Path(original_filename).suffix.lower()
                file_path = UPLOAD_DIR / f"{unique_stem}{extension}"
                uploaded_file.save(file_path)

                uploaded_dataframe = read_tabular_file(file_path)
                if uploaded_dataframe.empty:
                    safe_delete_file(str(file_path))
                    raise ValueError("Le fichier importé ne contient aucune ligne.")
                if uploaded_dataframe.shape[1] == 0:
                    safe_delete_file(str(file_path))
                    raise ValueError("Le fichier importé ne contient aucune colonne.")

                persist_uploaded_dataset(uploaded_dataframe, file_path, original_filename)
                session.pop("cleaning_report", None)

                flash(
                    f"Dataset « {original_filename} » importé avec succès : "
                    f"{uploaded_dataframe.shape[0]} lignes et {uploaded_dataframe.shape[1]} colonnes.",
                    "success",
                )
                return redirect(url_for("dashboard"))

            if action == "clean_dataset":
                metadata = get_uploaded_dataset_metadata()
                if not metadata:
                    raise ValueError("Importez d'abord un dataset.")

                source_path = Path(metadata["path"])
                if not source_path.exists():
                    raise FileNotFoundError("Le fichier source du dataset est introuvable.")

                source_dataframe = read_tabular_file(source_path)
                cleaned_dataframe, report = clean_dataset(
                    source_dataframe,
                    normalize_columns=request.form.get("normalize_columns") == "on",
                    remove_duplicates=request.form.get("remove_duplicates") == "on",
                    remove_empty_columns=request.form.get("remove_empty_columns") == "on",
                    fill_numeric_missing=request.form.get("fill_numeric_missing") == "on",
                    fill_text_missing=request.form.get("fill_text_missing") == "on",
                    clean_text_values=request.form.get("clean_text_values") == "on",
                    convert_dates=request.form.get("convert_dates") == "on",
                    mark_outliers=request.form.get("mark_outliers") == "on",
                )

                safe_delete_file(metadata.get("cleaned_path"))
                cleaned_path = save_cleaned_dataset(
                    df=cleaned_dataframe,
                    output_directory=CLEANED_DATA_DIR,
                    original_filename=metadata.get("original_filename", metadata["filename"]),
                )

                database_path = Path(metadata["database_path"])
                database_metadata = synchronize_dataset_database(cleaned_dataframe, database_path)

                metadata.update(
                    {
                        "cleaned_path": str(cleaned_path),
                        "row_count": int(cleaned_dataframe.shape[0]),
                        "column_count": int(cleaned_dataframe.shape[1]),
                        "columns": [str(column) for column in cleaned_dataframe.columns],
                        "sql_columns": database_metadata["columns"],
                        "column_mapping": database_metadata["column_mapping"],
                        "is_cleaned": True,
                    }
                )

                session["uploaded_dataset"] = metadata
                session["cleaning_report"] = report
                reset_nl_sql_conversation()
                session.modified = True

                flash(
                    f"Nettoyage terminé : {report['removed_duplicate_rows']} doublons supprimés, "
                    f"{report['final_missing_count']} valeurs manquantes restantes.",
                    "success",
                )
                return redirect(url_for("dashboard"))

            if action == "generate_ai_report":
                metadata = get_uploaded_dataset_metadata()
                if not metadata or dataframe is None:
                    raise ValueError("Importez d'abord un dataset.")

                upload_summary = build_dataset_summary(dataframe)
                data_profile = profile_dataset(dataframe)
                dynamic_kpis = calculate_dynamic_kpis(dataframe)
                chart_specs = generate_chart_specs(dataframe)
                ai_report = generate_report(
                    summary=upload_summary,
                    profile=data_profile,
                    kpis=dynamic_kpis,
                    dataset_name=metadata.get("original_filename", "dataset"),
                )

                # Mis en cache pour que le téléchargement PDF (route séparée
                # /download/ai-report) réutilise ce rapport déjà généré au
                # lieu de relancer un appel LLM complet et indépendant.
                session["cached_ai_report"] = {
                    "database_path": metadata.get("database_path"),
                    "ai_report": ai_report,
                }
                session.modified = True

            if action == "generate_multi_agent_report":
                metadata = get_uploaded_dataset_metadata()
                if not metadata:
                    raise ValueError("Importez d'abord un dataset.")

                database_path = metadata.get("database_path")
                if not database_path:
                    raise ValueError("La base SQLite du dataset n'est pas disponible.")

                multi_agent_result = run_pipeline(
                    database_path=database_path,
                    table_name=metadata.get("table_name", "dataset"),
                    dataset_name=metadata.get("original_filename", "dataset"),
                )

                if multi_agent_result.get("errors"):
                    flash(
                        "Le pipeline multi-agents a rencontré des avertissements "
                        "(voir le détail dans le rapport). Vérifiez notamment "
                        "qu'Ollama tourne bien en local pour les étapes d'analyse IA.",
                        "warning",
                    )

            if action == "run_nl_sql":
                metadata = get_uploaded_dataset_metadata()
                if not metadata:
                    raise ValueError("Importez d'abord un dataset.")

                nl_question = request.form.get("nl_question", "").strip()
                if not nl_question:
                    raise ValueError("Saisissez une question en langage naturel.")

                database_path = metadata.get("database_path")
                if not database_path:
                    raise ValueError("La base SQLite du dataset n'est pas disponible.")

                conversation_history = normalize_history(
                    session.get("nl_sql_history", [])
                )

                generated_sql = question_to_sql(
                    question=nl_question,
                    database_path=database_path,
                    table_name=metadata.get("table_name", "dataset"),
                    conversation_history=conversation_history,
                )

                result_dataframe = run_sql(
                    generated_sql,
                    database_path,
                    max_rows=1000,
                )

                nl_sql_columns = [str(column) for column in result_dataframe.columns]
                nl_sql_result = (
                    result_dataframe.where(pd.notna(result_dataframe), None)
                    .astype(object)
                    .values.tolist()
                )

                session["nl_sql_history"] = add_exchange(
                    conversation_history,
                    question=nl_question,
                    sql=generated_sql,
                )
                session.modified = True

            if action == "reset_nl_sql":
                reset_nl_sql_conversation()
                flash("La mémoire de l'assistant SQL a été réinitialisée.", "success")
                return redirect(url_for("dashboard"))

            if action == "run_sql":
                metadata = get_uploaded_dataset_metadata()
                if not metadata:
                    raise ValueError("Importez d'abord un dataset.")

                sql_query = request.form.get("sql_query", "").strip()
                if not sql_query:
                    raise ValueError("Saisissez une requête SQL.")

                database_path = metadata.get("database_path")
                if not database_path:
                    raise ValueError("La base SQLite du dataset n'est pas disponible.")

                result_dataframe = run_sql(sql_query, database_path, max_rows=1000)
                sql_columns = [str(column) for column in result_dataframe.columns]
                sql_result = (
                    result_dataframe.where(pd.notna(result_dataframe), None)
                    .astype(object)
                    .values.tolist()
                )

            if action == "delete_dataset":
                delete_current_dataset_files()
                session.pop("uploaded_dataset", None)
                session.pop("cleaning_report", None)
                reset_nl_sql_conversation()
                session.modified = True
                flash("Le dataset actif a été supprimé.", "success")
                return redirect(url_for("dashboard"))

        except Exception as exception:
            if action == "run_sql":
                sql_error = str(exception)
            elif action == "run_nl_sql":
                nl_sql_error = str(exception)
            elif action == "generate_ai_report":
                report_error = str(exception)
            elif action == "generate_multi_agent_report":
                multi_agent_error = str(exception)
            else:
                flash(str(exception), "danger")
                return redirect(url_for("dashboard"))

        metadata = get_uploaded_dataset_metadata()
        dataframe = load_active_dataframe()
        if dataframe is not None:
            upload_summary = build_dataset_summary(dataframe)
            upload_preview = build_preview(dataframe)
            data_profile = profile_dataset(dataframe)
            dynamic_kpis = calculate_dynamic_kpis(dataframe)
            chart_specs = generate_chart_specs(dataframe)

    return render_template(
        "dashboard.html",
        uploaded_dataset=metadata,
        uploaded_filename=metadata.get("original_filename") if metadata else None,
        upload_summary=upload_summary,
        upload_preview=upload_preview,
        data_profile=data_profile,
        dynamic_kpis=dynamic_kpis,
        kpis=dynamic_kpis,
        cleaning_report=cleaning_report,
        sql_query=sql_query,
        sql_columns=sql_columns,
        sql_result=sql_result,
        sql_error=sql_error,
        nl_question=nl_question,
        generated_sql=generated_sql,
        nl_sql_columns=nl_sql_columns,
        nl_sql_result=nl_sql_result,
        nl_sql_error=nl_sql_error,
        nl_sql_history=normalize_history(session.get("nl_sql_history", [])),
        chart_specs=chart_specs,
        ai_report=ai_report,
        report_error=report_error,
        multi_agent_result=multi_agent_result,
        multi_agent_error=multi_agent_error,
    )


@app.route("/download/cleaned-dataset")
def download_cleaned_dataset():
    metadata = get_uploaded_dataset_metadata()
    if not metadata:
        flash("Aucun dataset actif.", "danger")
        return redirect(url_for("dashboard"))

    cleaned_path = metadata.get("cleaned_path")
    if not cleaned_path:
        flash("Le dataset n'a pas encore été nettoyé.", "warning")
        return redirect(url_for("dashboard"))

    path = Path(cleaned_path)
    if not path.exists():
        flash("Le fichier nettoyé est introuvable.", "danger")
        return redirect(url_for("dashboard"))

    return send_file(path, as_attachment=True, download_name=path.name)


@app.route("/download/active-dataset")
def download_active_dataset():
    metadata = get_uploaded_dataset_metadata()
    active_path = get_active_dataset_path()
    if not metadata or active_path is None:
        flash("Aucun dataset actif.", "danger")
        return redirect(url_for("dashboard"))

    return send_file(active_path, as_attachment=True, download_name=active_path.name)


@app.route("/download/ai-report", methods=["POST"])
def download_ai_report():
    metadata = get_uploaded_dataset_metadata()
    dataframe = load_active_dataframe()
    if not metadata or dataframe is None:
        flash("Aucun dataset actif.", "danger")
        return redirect(url_for("dashboard"))

    try:
        summary = build_dataset_summary(dataframe)
        profile = profile_dataset(dataframe)
        kpis = calculate_dynamic_kpis(dataframe)

        # Réutilise le rapport déjà généré via le bouton "Générer le rapport"
        # s'il correspond bien au dataset actif, plutôt que de relancer un
        # appel LLM complet (plus lent, et redondant avec celui déjà affiché
        # à l'écran).
        cached = session.get("cached_ai_report") or {}
        if cached.get("database_path") == metadata.get("database_path") and cached.get("ai_report"):
            report = cached["ai_report"]
        else:
            report = generate_report(
                summary=summary,
                profile=profile,
                kpis=kpis,
                dataset_name=metadata.get("original_filename", "dataset"),
            )
            session["cached_ai_report"] = {
                "database_path": metadata.get("database_path"),
                "ai_report": report,
            }
            session.modified = True

        pdf_path = generate_pdf_report(
            summary=summary,
            profile=profile,
            kpis=kpis,
            ai_report=report,
            dataset_name=metadata.get("original_filename", "dataset"),
        )
        return send_file(pdf_path, as_attachment=True, download_name=pdf_path.name)
    except Exception as exception:
        flash(f"Impossible de générer le rapport PDF : {exception}", "danger")
        return redirect(url_for("dashboard"))


@app.route("/upload")
def upload_redirect():
    return redirect(url_for("dashboard"))


@app.errorhandler(413)
def file_too_large(_error):
    metadata = get_uploaded_dataset_metadata()
    dataframe = load_active_dataframe()

    upload_summary = build_dataset_summary(dataframe) if dataframe is not None else None
    upload_preview = build_preview(dataframe) if dataframe is not None else None
    data_profile = profile_dataset(dataframe) if dataframe is not None else None
    dynamic_kpis = calculate_dynamic_kpis(dataframe) if dataframe is not None else None

    return (
        render_template(
            "dashboard.html",
            uploaded_dataset=metadata,
            uploaded_filename=metadata.get("original_filename") if metadata else None,
            upload_summary=upload_summary,
            upload_preview=upload_preview,
            data_profile=data_profile,
            dynamic_kpis=dynamic_kpis,
            kpis=dynamic_kpis,
            cleaning_report=session.get("cleaning_report"),
            sql_query="",
            sql_columns=None,
            sql_result=None,
            sql_error=None,
            nl_question="",
            generated_sql="",
            nl_sql_columns=None,
            nl_sql_result=None,
            nl_sql_error=None,
            nl_sql_history=normalize_history(session.get("nl_sql_history", [])),
            chart_specs=generate_chart_specs(dataframe) if dataframe is not None else [],
            ai_report="",
            report_error=None,
            page_error="Le fichier est trop volumineux. Taille maximale : 50 Mo.",
        ),
        413,
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=config.port,
        debug=config.debug,
    )
