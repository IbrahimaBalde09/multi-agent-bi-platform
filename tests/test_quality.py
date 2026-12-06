"""Valeurs manquantes et aberrantes, cellule par cellule."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from agents.data_profiler_agent import profile_dataset
from agents.outliers import outlier_bounds, outlier_mask
from services.quality import cell_quality


def test_zero_iqr_column_has_no_outlier():
    """Régression : 'nombre_hospitalisations' vaut 0 pour la majorité ; avec
    IQR = 0, chaque hospitalisation devenait « aberrante » (1 374 cas)."""
    series = pd.Series([0] * 80 + [1] * 15 + [2] * 5)
    assert outlier_bounds(series, "nombre_hospitalisations") is None
    assert not outlier_mask(series).any()


def test_small_discrete_scales_keep_all_values_but_catch_typos():
    scores = pd.Series([1, 2, 3, 4, 5, 3, 3, 4, 2, 5] * 10 + [1] * 20)
    assert not outlier_mask(scores, "satisfaction_score").any()
    quantities = pd.Series([1, 2, 3, 2, 4, 1, 3, 2, 5, 7] * 10 + [999])
    assert outlier_mask(quantities, "quantity").sum() == 1


def test_far_out_fence_flags_only_extreme_values():
    rng = np.random.default_rng(1)
    series = pd.Series(np.append(rng.normal(100, 10, 500), [400.0, -250.0]))
    mask = outlier_mask(series, "revenue")
    assert mask.sum() == 2
    assert set(series[mask]) == {400.0, -250.0}


def test_identifier_columns_are_never_outliers():
    assert outlier_bounds(pd.Series(range(100)), "id_client") is None


def test_cell_quality_locates_missing_and_outlier_cells():
    df = pd.DataFrame(
        {
            "city": ["Lyon", None, "Paris", "Nice", None] * 20,
            "revenue": [100.0 + i % 7 for i in range(100)],
        }
    )
    df.loc[42, "revenue"] = 99_999.0
    q = cell_quality(df, profile_dataset(df))

    assert q["missing_total"] == 40
    assert q["outlier_total"] == 1
    city = next(c for c in q["columns"] if c["column"] == "city")
    assert city["missing_rows"][:3] == [2, 5, 7]  # numéros de lignes de données, base 1
    revenue = next(c for c in q["columns"] if c["column"] == "revenue")
    assert revenue["outlier_cells"] == [{"row": 43, "value": 99_999}]

    # Grille annotée : la cellule aberrante et une cellule vide sont marquées.
    row43 = next(r for r in q["issue_grid"]["rows"] if r["row"] == 43)
    assert row43["cells"][1] == [99_999, "outlier"]
    row2 = next(r for r in q["issue_grid"]["rows"] if r["row"] == 2)
    assert row2["cells"][0] == [None, "missing"]


def test_profile_and_cell_counts_agree():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": np.append(rng.normal(0, 1, 300), [50.0, 60.0]), "b": rng.normal(5, 1, 302)})
    profile = profile_dataset(df)
    assert profile["outlier_count"] == cell_quality(df, profile)["outlier_total"] == 2


def test_dashboard_shows_original_and_cleaned_views(tmp_path):
    from web import create_app

    app = create_app(
        {
            "TESTING": True,
            "CSRF_ENABLED": False,
            "UPLOAD_DIR": tmp_path / "u",
            "CLEANED_DATA_DIR": tmp_path / "c",
            "DATASETS_DIR": tmp_path / "d",
            "WORKSPACE_DIR": tmp_path / "w",
        }
    )
    rows = ["ville,montant"] + [f"{['Lyon', '', 'Nice'][i % 3]},{100 + i % 9}" for i in range(60)]
    rows[10] = "Lyon,99999"
    with app.test_client() as client:
        client.post(
            "/",
            data={
                "action": "upload_dataset",
                "dataset_file": (io.BytesIO("\n".join(rows).encode()), "v.csv"),
            },
            content_type="multipart/form-data",
        )
        before = client.get("/").get_data(as_text=True)
        assert "Valeurs manquantes" in before and "cell-missing" in before and "cell-outlier" in before
        assert "Fichier d'origine" not in before  # pas encore nettoyé : une seule vue

        client.post("/", data={"action": "clean_dataset", **{k: "on" for k in ("fill_text_missing",)}})
        after = client.get("/").get_data(as_text=True)
        assert "Fichier d'origine" in after and "Après nettoyage" in after
