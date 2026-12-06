"""Point d'entrée unique du pipeline multi-agents.

Expose une API stable à la couche web, indépendante des détails internes du
graphe LangGraph (agents/multi_agent_graph.py) :

* ``run_pipeline``    — exécution bloquante, retourne le résultat complet ;
* ``stream_pipeline`` — exécution en flux, un événement par étape (SSE).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from agents.multi_agent_graph import (
    AGENTS,
    EDGES,
    run_multi_agent_analysis,
    stream_multi_agent_analysis,
    summarize_state,
)

__all__ = ["AGENTS", "EDGES", "run_pipeline", "stream_pipeline"]


def run_pipeline(
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
) -> dict[str, Any]:
    state = run_multi_agent_analysis(
        database_path=database_path,
        table_name=table_name,
        dataset_name=dataset_name,
    )
    return summarize_state(state)


def stream_pipeline(
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
) -> Iterator[dict[str, Any]]:
    yield from stream_multi_agent_analysis(
        database_path=database_path,
        table_name=table_name,
        dataset_name=dataset_name,
    )
