from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


def normalize_column_name(column_name: str) -> str:
    """
    Transforme un nom de colonne en nom compatible SQL.

    Exemple :
        "Chiffre d'Affaires (€)" -> "chiffre_d_affaires"
    """
    normalized = unicodedata.normalize(
        "NFKD",
        str(column_name)
    )

    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )

    normalized = normalized.lower().strip()

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        normalized
    )

    normalized = re.sub(
        r"_+",
        "_",
        normalized
    )

    normalized = normalized.strip("_")

    if not normalized:
        normalized = "colonne"

    if normalized[0].isdigit():
        normalized = f"col_{normalized}"

    return normalized


def make_unique_column_names(columns) -> list[str]:
    """
    Garantit que tous les noms de colonnes sont uniques.
    """
    used_names = {}
    unique_columns = []

    for column in columns:
        base_name = normalize_column_name(column)

        if base_name not in used_names:
            used_names[base_name] = 1
            unique_columns.append(base_name)

        else:
            used_names[base_name] += 1

            unique_columns.append(
                f"{base_name}_{used_names[base_name]}"
            )

    return unique_columns


def clean_text_series(series: pd.Series) -> pd.Series:
    """
    Nettoie une colonne textuelle.
    """
    cleaned = series.copy()

    cleaned = cleaned.apply(
        lambda value: value.strip()
        if isinstance(value, str)
        else value
    )

    cleaned = cleaned.replace(
        {
            "": np.nan,
            "nan": np.nan,
            "none": np.nan,
            "null": np.nan,
            "n/a": np.nan,
            "na": np.nan
        }
    )

    return cleaned


def is_probable_date_column(
    series: pd.Series,
    column_name: str
) -> bool:
    """
    Détermine si une colonne est probablement une date.
    """
    date_keywords = {
        "date",
        "datetime",
        "timestamp",
        "created_at",
        "updated_at",
        "order_date",
        "purchase_date"
    }

    normalized_name = normalize_column_name(column_name)

    if any(
        keyword in normalized_name
        for keyword in date_keywords
    ):
        return True

    non_null = series.dropna()

    if non_null.empty:
        return False

    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return False

    parsed = pd.to_datetime(
        non_null,
        errors="coerce"
    )

    return float(parsed.notna().mean()) >= 0.80


def detect_numeric_outliers(
    series: pd.Series
) -> pd.Series:
    """
    Retourne un masque booléen indiquant les valeurs
    aberrantes selon la méthode IQR.
    """
    numeric_series = pd.to_numeric(
        series,
        errors="coerce"
    )

    valid_values = numeric_series.dropna()

    result = pd.Series(
        False,
        index=series.index
    )

    if len(valid_values) < 4:
        return result

    q1 = valid_values.quantile(0.25)
    q3 = valid_values.quantile(0.75)
    iqr = q3 - q1

    if iqr == 0:
        return result

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    result = (
        (numeric_series < lower_bound)
        | (numeric_series > upper_bound)
    ).fillna(False)

    return result


def clean_dataset(
    df: pd.DataFrame,
    normalize_columns: bool = True,
    remove_duplicates: bool = True,
    remove_empty_columns: bool = True,
    fill_numeric_missing: bool = True,
    fill_text_missing: bool = True,
    clean_text_values: bool = True,
    convert_dates: bool = True,
    mark_outliers: bool = True
) -> tuple[pd.DataFrame, dict]:
    """
    Nettoie un DataFrame selon les options sélectionnées.

    Retourne :
        dataframe nettoyé,
        rapport de nettoyage.
    """
    cleaned_df = df.copy()

    original_row_count = int(cleaned_df.shape[0])
    original_column_count = int(cleaned_df.shape[1])
    original_missing_count = int(
        cleaned_df.isna().sum().sum()
    )

    report = {
        "original_row_count": original_row_count,
        "original_column_count": original_column_count,
        "original_missing_count": original_missing_count,
        "renamed_columns": {},
        "removed_empty_columns": [],
        "removed_duplicate_rows": 0,
        "filled_numeric_values": {},
        "filled_text_values": {},
        "converted_date_columns": [],
        "invalid_date_values": {},
        "outlier_columns": {},
        "final_row_count": 0,
        "final_column_count": 0,
        "final_missing_count": 0
    }

    # --------------------------------------------------------
    # Normalisation des noms de colonnes
    # --------------------------------------------------------

    if normalize_columns:
        old_columns = [
            str(column)
            for column in cleaned_df.columns
        ]

        new_columns = make_unique_column_names(
            cleaned_df.columns
        )

        report["renamed_columns"] = {
            old: new
            for old, new in zip(
                old_columns,
                new_columns
            )
            if old != new
        }

        cleaned_df.columns = new_columns

    # --------------------------------------------------------
    # Suppression des colonnes entièrement vides
    # --------------------------------------------------------

    if remove_empty_columns:
        empty_columns = [
            str(column)
            for column in cleaned_df.columns
            if cleaned_df[column].isna().all()
        ]

        report["removed_empty_columns"] = (
            empty_columns
        )

        if empty_columns:
            cleaned_df = cleaned_df.drop(
                columns=empty_columns
            )

    # --------------------------------------------------------
    # Nettoyage des colonnes textuelles
    # --------------------------------------------------------

    if clean_text_values:
        text_columns = cleaned_df.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in text_columns:
            cleaned_df[column] = clean_text_series(
                cleaned_df[column]
            )

    # --------------------------------------------------------
    # Conversion des dates probables
    # --------------------------------------------------------

    if convert_dates:
        for column in list(cleaned_df.columns):
            series = cleaned_df[column]

            if not is_probable_date_column(
                series,
                column
            ):
                continue

            missing_before = int(
                series.isna().sum()
            )

            converted = pd.to_datetime(
                series,
                errors="coerce"
            )

            missing_after = int(
                converted.isna().sum()
            )

            invalid_count = max(
                0,
                missing_after - missing_before
            )

            cleaned_df[column] = converted

            report[
                "converted_date_columns"
            ].append(column)

            if invalid_count > 0:
                report["invalid_date_values"][
                    column
                ] = invalid_count

    # --------------------------------------------------------
    # Valeurs manquantes numériques
    # --------------------------------------------------------

    if fill_numeric_missing:
        numeric_columns = cleaned_df.select_dtypes(
            include=["number"]
        ).columns

        for column in numeric_columns:
            missing_count = int(
                cleaned_df[column].isna().sum()
            )

            if missing_count == 0:
                continue

            median_value = cleaned_df[
                column
            ].median()

            if pd.isna(median_value):
                continue

            cleaned_df[column] = cleaned_df[
                column
            ].fillna(median_value)

            report["filled_numeric_values"][
                column
            ] = {
                "count": missing_count,
                "strategy": "median",
                "value": float(median_value)
            }

    # --------------------------------------------------------
    # Valeurs manquantes textuelles
    # --------------------------------------------------------

    if fill_text_missing:
        text_columns = cleaned_df.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in text_columns:
            missing_count = int(
                cleaned_df[column].isna().sum()
            )

            if missing_count == 0:
                continue

            cleaned_df[column] = cleaned_df[
                column
            ].fillna("Inconnu")

            report["filled_text_values"][
                column
            ] = {
                "count": missing_count,
                "strategy": "constant",
                "value": "Inconnu"
            }

    # --------------------------------------------------------
    # Suppression des doublons
    # --------------------------------------------------------

    if remove_duplicates:
        duplicate_count = int(
            cleaned_df.duplicated().sum()
        )

        report["removed_duplicate_rows"] = (
            duplicate_count
        )

        if duplicate_count > 0:
            cleaned_df = (
                cleaned_df
                .drop_duplicates()
                .reset_index(drop=True)
            )

    # --------------------------------------------------------
    # Marquage des valeurs aberrantes
    # --------------------------------------------------------

    if mark_outliers:
        numeric_columns = list(
            cleaned_df.select_dtypes(
                include=["number"]
            ).columns
        )

        global_outlier_mask = pd.Series(
            False,
            index=cleaned_df.index
        )

        for column in numeric_columns:
            column_mask = detect_numeric_outliers(
                cleaned_df[column]
            )

            outlier_count = int(
                column_mask.sum()
            )

            if outlier_count == 0:
                continue

            report["outlier_columns"][
                column
            ] = outlier_count

            global_outlier_mask = (
                global_outlier_mask
                | column_mask
            )

        cleaned_df["is_outlier"] = (
            global_outlier_mask
        )

    report["final_row_count"] = int(
        cleaned_df.shape[0]
    )

    report["final_column_count"] = int(
        cleaned_df.shape[1]
    )

    report["final_missing_count"] = int(
        cleaned_df.isna().sum().sum()
    )

    return cleaned_df, report


def save_cleaned_dataset(
    df: pd.DataFrame,
    output_directory: Path,
    original_filename: str
) -> Path:
    """
    Sauvegarde le dataset nettoyé au format CSV.
    """
    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    original_stem = Path(
        original_filename
    ).stem

    safe_stem = normalize_column_name(
        original_stem
    )

    output_path = (
        output_directory
        / f"{safe_stem}_cleaned.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    return output_path