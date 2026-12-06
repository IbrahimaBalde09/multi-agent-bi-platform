from pathlib import Path

import pandas as pd
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}
MAX_PREVIEW_ROWS = 20


def get_file_extension(filename: str) -> str:
    """
    Retourne l'extension du fichier en minuscules.
    """
    if "." not in filename:
        return ""

    return filename.rsplit(".", 1)[1].lower()


def is_allowed_file(filename: str) -> bool:
    """
    Vérifie que le fichier possède une extension autorisée.
    """
    return get_file_extension(filename) in ALLOWED_EXTENSIONS


def save_uploaded_file(
    uploaded_file: FileStorage,
    upload_directory: Path
) -> Path:
    """
    Sécurise le nom du fichier puis l'enregistre dans uploads/.
    """
    if not uploaded_file or not uploaded_file.filename:
        raise ValueError("Aucun fichier n'a été sélectionné.")

    if not is_allowed_file(uploaded_file.filename):
        raise ValueError(
            "Format non autorisé. Utilise un fichier CSV, XLSX ou XLS."
        )

    upload_directory.mkdir(parents=True, exist_ok=True)

    safe_filename = secure_filename(uploaded_file.filename)

    if not safe_filename:
        raise ValueError("Le nom du fichier est invalide.")

    file_path = upload_directory / safe_filename
    uploaded_file.save(file_path)

    return file_path


def read_tabular_file(file_path: Path) -> pd.DataFrame:
    """
    Charge un fichier CSV ou Excel dans un DataFrame Pandas.
    """
    extension = file_path.suffix.lower()

    if extension == ".csv":
        return read_csv_with_fallback(file_path)

    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError("Le format de ce fichier n'est pas pris en charge.")


def read_csv_with_fallback(file_path: Path) -> pd.DataFrame:
    """
    Essaie plusieurs encodages et détecte automatiquement
    le séparateur du fichier CSV.
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_error = None

    for encoding in encodings:
        try:
            return pd.read_csv(
                file_path,
                encoding=encoding,
                sep=None,
                engine="python"
            )
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            last_error = error

    raise ValueError(
        "Impossible de lire le CSV. Vérifie son encodage et son séparateur."
    ) from last_error


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Retourne les premières informations sur le dataset.
    """
    return {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": df.columns.astype(str).tolist(),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }


def get_preview_html(df: pd.DataFrame) -> str:
    """
    Génère un aperçu HTML limité aux premières lignes.
    """
    return df.head(MAX_PREVIEW_ROWS).to_html(
        classes="table",
        index=False,
        border=0
    )