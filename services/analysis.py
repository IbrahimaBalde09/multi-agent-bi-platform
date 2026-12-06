"""Lecture des fichiers tabulaires et analyse du dataset actif, avec cache.

Le tableau de bord recalculait profil, KPI et graphiques à chaque requête
(et deux fois par POST). L'analyse est désormais mémoïsée sur l'empreinte
du fichier (chemin, date de modification, taille) : elle n'est recalculée
que lorsque le dataset change réellement (import, nettoyage).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from agents.chart_agent import generate_chart_specs
from agents.data_profiler_agent import profile_dataset
from agents.kpi_agent import calculate_dynamic_kpis
from services.quality import cell_quality

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

_CSV_ATTEMPTS: tuple[dict[str, Any], ...] = (
    {"encoding": "utf-8-sig", "sep": None, "engine": "python"},
    {"encoding": "utf-8", "sep": None, "engine": "python"},
    {"encoding": "latin-1", "sep": None, "engine": "python"},
    {"encoding": "utf-8-sig", "sep": ";"},
    {"encoding": "latin-1", "sep": ";"},
    {"encoding": "utf-8-sig", "sep": ","},
)


HEADER_SCAN_ROWS = 20


def detect_header_row(raw: pd.DataFrame) -> int:
    """Indice de la ligne d'en-têtes d'une feuille lue avec ``header=None``.

    Les exports métier commencent souvent par un titre ou une description
    (une cellule remplie sur une ligne), et les vrais en-têtes viennent
    après. Si la première ligne est déjà « pleine », on la garde : la
    détection ne s'active que lorsqu'elle est clairement clairsemée.
    """
    if raw.empty:
        return 0
    filled = raw.notna().sum(axis=1)
    width = int(filled.max())
    if width < 2 or filled.iloc[0] >= 0.8 * width:
        return 0
    for position, (_, row) in enumerate(raw.iterrows()):
        values = row.dropna()
        if len(values) < max(2, 0.8 * width):
            continue
        labels = [str(v).strip() for v in values]
        if all(isinstance(v, str) for v in values) and len(set(labels)) == len(labels):
            return position
    return 0


def allowed_file(filename: str) -> bool:
    return bool(filename) and Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def read_tabular_file(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        last_exception: Exception | None = None
        for options in _CSV_ATTEMPTS:
            try:
                dataframe = pd.read_csv(file_path, **options)
                if dataframe.shape[1] > 0:
                    return dataframe
            except Exception as exception:  # noqa: BLE001 - on essaie la variante suivante
                last_exception = exception
        detail = f" Détail : {last_exception}" if last_exception else ""
        raise ValueError(f"Impossible de lire le fichier CSV.{detail}")

    if suffix in {".xlsx", ".xls"}:
        raw = pd.read_excel(file_path, header=None, nrows=HEADER_SCAN_ROWS)
        return pd.read_excel(file_path, header=detect_header_row(raw))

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
    head = dataframe.head(max_rows)
    preview = head.astype(object).where(pd.notna(head), None)
    return {
        "columns": [str(column) for column in preview.columns],
        "rows": preview.values.tolist(),
    }


def dataframe_to_rows(dataframe: pd.DataFrame) -> list[list[Any]]:
    return dataframe.astype(object).where(pd.notna(dataframe), None).values.tolist()


@dataclass(frozen=True)
class DatasetAnalysis:
    summary: dict[str, Any]
    preview: dict[str, Any]
    profile: dict[str, Any]
    kpis: dict[str, Any]
    charts: list[dict[str, Any]]
    cells: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _fingerprint(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=8)
def _analyze_cached(path_str: str, _mtime_ns: int, _size: int) -> DatasetAnalysis:
    timings: dict[str, float] = {}

    def timed(label: str, function, *args):
        started = time.perf_counter()
        value = function(*args)
        timings[label] = round((time.perf_counter() - started) * 1000, 1)
        return value

    dataframe = timed("read", read_tabular_file, Path(path_str))
    profile = timed("profile", profile_dataset, dataframe)
    return DatasetAnalysis(
        summary=timed("summary", build_dataset_summary, dataframe),
        preview=timed("preview", build_preview, dataframe),
        profile=profile,
        kpis=timed("kpis", calculate_dynamic_kpis, dataframe),
        charts=timed("charts", generate_chart_specs, dataframe),
        cells=timed("cells", cell_quality, dataframe, profile),
        timings_ms=timings,
    )


def analyze_file(path: Path) -> DatasetAnalysis:
    """Analyse complète du fichier, recalculée uniquement s'il a changé."""
    return _analyze_cached(*_fingerprint(path))


def clear_analysis_cache() -> None:
    _analyze_cached.cache_clear()
