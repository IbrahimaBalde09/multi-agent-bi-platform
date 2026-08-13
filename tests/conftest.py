"""Fixtures partagées pour la suite de tests."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Petit dataset générique (ventes) utilisé par plusieurs tests."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=60, freq="D"),
            "region": ["Nord", "Sud", "Est", "Ouest"] * 15,
            "revenue": [100 + i * 3 + (80 if i % 11 == 0 else 0) for i in range(60)],
            "quantity": [5 + (i % 7) for i in range(60)],
        }
    )


@pytest.fixture
def sample_sqlite_db(tmp_path, sample_dataframe) -> Path:
    """Base SQLite de test créée à partir de sample_dataframe, via le vrai
    pipeline de création utilisé par l'application (services.dataset_service)."""
    from services.dataset_service import create_dataset_database

    db_path = tmp_path / "test_dataset.sqlite"
    create_dataset_database(sample_dataframe, db_path, table_name="dataset")
    return db_path
