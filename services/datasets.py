"""Cycle de vie du dataset actif : import, nettoyage, suppression.

Toutes les fonctions lisent les répertoires dans ``current_app.config``
(UPLOAD_DIR, CLEANED_DATA_DIR, DATASETS_DIR) et l'état dans le store
``services.workspace`` : aucune donnée volumineuse ne transite par le cookie.
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from flask import current_app
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from agents.data_cleaner_agent import clean_dataset, save_cleaned_dataset
from services import workspace
from services.analysis import allowed_file, read_tabular_file
from services.dataset_service import create_dataset_database, delete_dataset_database

CLEANING_OPTIONS: tuple[tuple[str, str], ...] = (
    ("normalize_columns", "Normaliser les noms de colonnes"),
    ("remove_duplicates", "Supprimer les doublons"),
    ("remove_empty_columns", "Supprimer les colonnes vides"),
    ("fill_numeric_missing", "Compléter les valeurs numériques"),
    ("fill_text_missing", "Compléter les textes manquants"),
    ("clean_text_values", "Nettoyer les textes"),
    ("convert_dates", "Convertir les dates"),
    ("mark_outliers", "Marquer les valeurs aberrantes"),
)


def _dir(key: str) -> Path:
    directory = Path(current_app.config[key])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def metadata() -> dict[str, Any] | None:
    value = workspace.get("dataset")
    return value if isinstance(value, dict) else None


def active_path() -> Path | None:
    meta = metadata()
    if not meta:
        return None
    for key in ("cleaned_path", "path"):
        value = meta.get(key)
        if value and Path(value).exists():
            return Path(value)
    return None


def require() -> dict[str, Any]:
    meta = metadata()
    if not meta:
        raise ValueError("Importez d'abord un dataset.")
    if not meta.get("database_path"):
        raise ValueError("La base SQLite du dataset n'est pas disponible.")
    return meta


def _safe_unlink(value: str | None) -> None:
    if not value:
        return
    try:
        path = Path(value)
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def delete_current() -> None:
    meta = metadata()
    if meta:
        _safe_unlink(meta.get("path"))
        _safe_unlink(meta.get("cleaned_path"))
        if meta.get("database_path"):
            with contextlib.suppress(OSError):
                delete_dataset_database(Path(meta["database_path"]))
    workspace.clear()


def _unique_stem(original_filename: str) -> str:
    stem = Path(secure_filename(original_filename)).stem or "dataset"
    return f"{stem}_{uuid.uuid4().hex[:10]}"


def _database_fields(dataframe: pd.DataFrame, database_path: Path) -> dict[str, Any]:
    database = create_dataset_database(dataframe=dataframe, database_path=database_path, table_name="dataset")
    return {
        "table_name": database["table_name"],
        "row_count": int(dataframe.shape[0]),
        "column_count": int(dataframe.shape[1]),
        "columns": [str(column) for column in dataframe.columns],
        "sql_columns": database["columns"],
        "column_mapping": database["column_mapping"],
    }


def import_upload(uploaded_file: FileStorage | None) -> dict[str, Any]:
    if uploaded_file is None or not uploaded_file.filename:
        raise ValueError("Sélectionnez un fichier à importer.")

    original_filename = uploaded_file.filename
    if not allowed_file(original_filename):
        raise ValueError("Format invalide. Utilisez CSV, XLSX ou XLS.")

    delete_current()

    stem = _unique_stem(original_filename)
    file_path = _dir("UPLOAD_DIR") / f"{stem}{Path(original_filename).suffix.lower()}"
    uploaded_file.save(file_path)

    try:
        dataframe = read_tabular_file(file_path)
        if dataframe.empty:
            raise ValueError("Le fichier importé ne contient aucune ligne.")
        if dataframe.shape[1] == 0:
            raise ValueError("Le fichier importé ne contient aucune colonne.")
        database_path = _dir("DATASETS_DIR") / f"{stem}.sqlite"
        meta = {
            "original_filename": original_filename,
            "filename": file_path.name,
            "path": str(file_path),
            "cleaned_path": None,
            "database_path": str(database_path),
            "is_cleaned": False,
            **_database_fields(dataframe, database_path),
        }
    except Exception:
        _safe_unlink(str(file_path))
        raise

    workspace.update(dataset=meta, cleaning_report=None, nl_sql_history=None, ai_report=None)
    return meta


def clean_active(options: dict[str, bool]) -> dict[str, Any]:
    meta = require()
    source_path = Path(meta["path"])
    if not source_path.exists():
        raise FileNotFoundError("Le fichier source du dataset est introuvable.")

    cleaned_dataframe, report = clean_dataset(read_tabular_file(source_path), **options)

    _safe_unlink(meta.get("cleaned_path"))
    cleaned_path = save_cleaned_dataset(
        df=cleaned_dataframe,
        output_directory=_dir("CLEANED_DATA_DIR"),
        original_filename=meta.get("original_filename", meta["filename"]),
    )

    meta.update(
        cleaned_path=str(cleaned_path),
        is_cleaned=True,
        **_database_fields(cleaned_dataframe, Path(meta["database_path"])),
    )
    workspace.update(dataset=meta, cleaning_report=report, nl_sql_history=None, ai_report=None)
    return report
