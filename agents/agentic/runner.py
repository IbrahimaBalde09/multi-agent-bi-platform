"""Exécution d'un tour agentique : session MCP, modèle, mémoire, flux d'événements.

La mémoire conversationnelle est portée par un *checkpointer* LangGraph,
indexé par ``thread_id`` (l'identifiant d'espace de travail côté web) :
chaque tour reprend l'état du précédent, dont l'historique des échanges.
``InMemorySaver`` suffit pour un processus unique ; en production
multi-instances, on le remplacerait par ``SqliteSaver`` ou ``PostgresSaver``
sans autre changement.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from agents.agentic.graph import build_agentic_graph
from agents.agentic.specialists import catalog
from agents.agentic.tools import ToolContext
from mcp_server.client import MCPSession, MCPToolError

MAX_TOOL_CALLS = 24
RECURSION_LIMIT = 25

_checkpointer = InMemorySaver()
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_agentic_graph(checkpointer=_checkpointer)
    return _graph


def default_model() -> Any | None:
    """Modèle de chat si le fournisseur répond, sinon ``None`` (mode dégradé immédiat)."""
    from utils.llm_provider import check_llm, get_chat_model

    if not check_llm().get("ready"):
        return None
    try:
        return get_chat_model()
    except Exception:  # noqa: BLE001
        return None


def reset_memory(thread_id: str) -> None:
    with contextlib.suppress(Exception):
        _checkpointer.delete_thread(thread_id)


def conversation(thread_id: str) -> list[dict[str, str]]:
    """Historique des tours de ce fil (questions et réponses finales)."""
    try:
        snapshot = get_graph().get_state({"configurable": {"thread_id": thread_id}})
    except Exception:  # noqa: BLE001
        return []
    return list((snapshot.values or {}).get("history") or [])


def stream_agent_run(
    goal: str,
    database_path: str,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
    thread_id: str = "default",
    model: Any | None = ...,  # type: ignore[assignment]
    session_factory: Callable[[], Any] | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
) -> Iterator[dict[str, Any]]:
    """Exécute un tour et émet les événements de la trace, puis ``complete``.

    Événements : ``session``, ``agent_start``, ``plan``, ``thought``,
    ``tool_call``, ``tool_result``, ``fallback``, ``agent_done``, ``draft``,
    ``critique``, ``final``, ``complete`` (ou ``error``).
    """
    started = time.perf_counter()
    model = default_model() if model is ... else model
    try:
        session = (session_factory or (lambda: MCPSession().start()))()
    except MCPToolError as exception:
        yield {"type": "error", "message": str(exception)}
        return

    trace: list[dict[str, Any]] = []
    try:
        specs = session.list_tool_specs()
        yield {
            "type": "session",
            "startup_ms": round((time.perf_counter() - started) * 1000, 1),
            "tools": [spec["name"] for spec in specs],
            "specialists": catalog(),
            "llm": model is not None,
        }
        context = ToolContext(session, database_path, table_name, max_calls=max_tool_calls)
        config = {
            "configurable": {
                "thread_id": thread_id,
                "model": model,
                "context": context,
                "tool_specs": specs,
            },
            "recursion_limit": RECURSION_LIMIT,
        }
        for event in get_graph().stream(
            {"goal": goal, "dataset_name": dataset_name}, config=config, stream_mode="custom"
        ):
            trace.append(event)
            yield event

        state = get_graph().get_state({"configurable": {"thread_id": thread_id}}).values
    except Exception as exception:  # noqa: BLE001 - remonté au client
        yield {"type": "error", "message": str(exception)}
        return
    finally:
        with contextlib.suppress(Exception):
            session.close()

    yield {
        "type": "complete",
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
        "tool_calls": sum(1 for call in context.calls if call is not None),
        "result": {
            "goal": goal,
            "plan": state.get("plan"),
            "plan_rationale": state.get("plan_rationale"),
            "findings": state.get("findings"),
            "final_answer": state.get("final_answer"),
            "critique": state.get("critique"),
            "grounding": state.get("grounding"),
            "revisions": state.get("revisions", 0),
            "errors": state.get("errors") or [],
            "turns": len(state.get("history") or []),
        },
    }


def run_agent(goal: str, database_path: str, **kwargs: Any) -> dict[str, Any]:
    """Version bloquante : retourne le résultat final et la trace complète."""
    trace: list[dict[str, Any]] = []
    for event in stream_agent_run(goal, database_path, **kwargs):
        trace.append(event)
        if event["type"] == "error":
            raise RuntimeError(event["message"])
    complete = trace[-1]
    return {**complete["result"], "trace": trace[:-1], "total_ms": complete["total_ms"]}
