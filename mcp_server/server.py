"""Serveur MCP (Model Context Protocol) de la plateforme BI.

Ce serveur expose les capacités d'analyse de données de la plateforme
(profilage, calcul de KPI, détection d'anomalies, prévision, requêtes SQL
en lecture seule) sous forme d'outils MCP standardisés, consommables par
n'importe quel client MCP — pas seulement notre application Flask.

Chaque outil prend en paramètre le chemin de la base SQLite du dataset
actif (créée par services.dataset_service au moment de l'upload), ce qui
rend le serveur totalement générique : il ne dépend d'aucun fichier de
données figé.

Lancement en développement/debug (via l'inspecteur MCP officiel) :
    mcp dev mcp_server/server.py

Le serveur est normalement démarré comme sous-processus par
mcp_server.client.MCPBIClient, qui lui parle en stdio.
"""

import sys
import warnings
from pathlib import Path
from typing import Any

# Permet l'exécution directe du fichier (mcp dev, python mcp_server/server.py)
# en plus de l'import normal en tant que package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from agents.anomaly_agent import detect_anomalies  # noqa: E402
from agents.data_profiler_agent import profile_dataset  # noqa: E402
from agents.forecast_agent import forecast_metric  # noqa: E402
from agents.kpi_agent import calculate_dynamic_kpis  # noqa: E402
from agents.query_validator import validate_against_database  # noqa: E402
from agents.sql_agent import run_sql  # noqa: E402
from services.dataset_service import read_dataset_database  # noqa: E402

# Le serveur parle sur stdio : on garde stderr silencieux pour ne pas noyer
# les journaux du processus parent (Flask, pytest).
warnings.filterwarnings("ignore", category=UserWarning)
mcp = FastMCP("bi-platform", log_level="WARNING")


def _load_dataset(database_path: str, table_name: str):
    """Recharge le dataset actif depuis sa base SQLite dédiée."""
    return read_dataset_database(Path(database_path), table_name)


@mcp.tool()
def describe_schema(database_path: str, table_name: str = "dataset", sample_rows: int = 3) -> dict[str, Any]:
    """Décrit la table du dataset actif : colonnes, types SQL, nombre de lignes
    et quelques lignes d'exemple. À appeler en premier pour écrire du SQL juste.
    """
    from agents.nl_sql_agent import get_database_schema

    schema = get_database_schema(database_path, table_name)
    dataframe = _load_dataset(database_path, table_name)
    sample = dataframe.head(max(0, min(int(sample_rows), 10)))
    schema["row_count"] = len(dataframe)
    schema["sample_rows"] = sample.astype(object).where(sample.notna(), None).astype(str).to_dict("records")
    return schema


@mcp.tool()
def profile_active_dataset(database_path: str, table_name: str = "dataset") -> dict[str, Any]:
    """Calcule le profil qualité complet du dataset actif.

    Retourne : nombre de lignes/colonnes, taux de valeurs manquantes,
    doublons, types sémantiques détectés par colonne, score de qualité.
    """
    dataframe = _load_dataset(database_path, table_name)
    return profile_dataset(dataframe)


@mcp.tool()
def get_kpis(database_path: str, table_name: str = "dataset") -> dict[str, Any]:
    """Calcule les indicateurs clés (KPI) génériques du dataset actif.

    Détecte automatiquement les colonnes numériques, catégorielles et
    temporelles pertinentes, sans hypothèse préalable sur le schéma.
    """
    dataframe = _load_dataset(database_path, table_name)
    return calculate_dynamic_kpis(dataframe)


@mcp.tool()
def detect_dataset_anomalies(
    database_path: str,
    table_name: str = "dataset",
    contamination: float | None = None,
) -> dict[str, Any]:
    """Détecte les lignes nettement atypiques du dataset actif.

    Sans proportion imposée : Isolation Forest (barrière de Tukey sur les
    scores) et z-score robuste par colonne. Chaque ligne signalée est
    expliquée par ses colonnes extrêmes. ``contamination`` (0 à 0,5),
    facultatif, force l'ancien mode « les X % les plus atypiques ».
    """
    dataframe = _load_dataset(database_path, table_name)
    return detect_anomalies(dataframe, contamination=contamination)


@mcp.tool()
def forecast_dataset_metric(
    database_path: str,
    table_name: str = "dataset",
    metric: str = "",
) -> dict[str, Any]:
    """Prévoit la prochaine période d'une métrique numérique du dataset actif.

    Si metric est une chaîne vide, l'outil choisit automatiquement la colonne
    numérique la plus variable comme métrique à prévoir.
    """
    dataframe = _load_dataset(database_path, table_name)
    return forecast_metric(dataframe, metric=metric or None)


@mcp.tool()
def run_readonly_sql(
    database_path: str,
    query: str,
    table_name: str = "dataset",
    max_rows: int = 200,
) -> dict[str, Any]:
    """Exécute une requête SQL en lecture seule sur le dataset actif.

    Sécurité : SELECT/WITH uniquement, une seule instruction, table et
    colonnes validées contre le schéma réel avant exécution (voir
    agents.query_validator). Toute tentative d'écriture est rejetée.
    """
    result = run_sql(query, database_path, max_rows=max_rows, table_name=table_name)
    return {
        "columns": [str(column) for column in result.columns],
        "rows": result.where(result.notna(), None).astype(object).values.tolist(),
        "row_count": len(result),
        "was_truncated": bool(result.attrs.get("was_truncated", False)),
    }


@mcp.tool()
def validate_sql(database_path: str, query: str, table_name: str = "dataset") -> dict[str, Any]:
    """Valide une requête SQL sans l'exécuter (vérifie table et colonnes autorisées)."""
    try:
        validated = validate_against_database(
            query=query,
            database_path=Path(database_path),
            allowed_tables={table_name},
        )
        return {"valid": True, "normalized_query": validated, "error": None}
    except Exception as exception:  # noqa: BLE001 - on veut renvoyer l'erreur au client MCP
        return {"valid": False, "normalized_query": None, "error": str(exception)}


if __name__ == "__main__":
    mcp.run()
