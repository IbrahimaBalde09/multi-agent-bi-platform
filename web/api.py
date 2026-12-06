"""API JSON et flux Server-Sent Events.

Endpoints ::

    GET  /api/health              état du service et fournisseur LLM
    GET  /api/mcp/tools           outils découverts sur le serveur MCP
    POST /api/sql                 SQL manuel, lecture seule
    POST /api/ask                 question en langage naturel -> SQL -> résultat
    POST /api/ask/reset           efface la mémoire conversationnelle
    GET  /api/pipeline/stream     exécution du pipeline multi-agents en direct (SSE)
    POST /api/agent/goal          enregistre un objectif pour l'agent autonome -> run_id
    GET  /api/agent/stream        exécution agentique en direct (SSE), ?run=<run_id>
    GET  /api/agent/history       mémoire conversationnelle de l'agent
    POST /api/agent/reset         efface cette mémoire
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from flask import Blueprint, Response, jsonify, request, stream_with_context

from agents.agentic.runner import conversation, reset_memory, stream_agent_run
from agents.agentic.specialists import catalog
from agents.conversation_agent import add_exchange, normalize_history
from agents.nl_sql_agent import question_to_sql
from agents.orchestrator import AGENTS, EDGES, stream_pipeline
from agents.sql_agent import run_sql
from mcp_server.client import MCPBIClient
from services import datasets, workspace
from services.analysis import dataframe_to_rows
from utils.llm_provider import check_llm, describe_provider

api = Blueprint("api", __name__, url_prefix="/api")
log = logging.getLogger(__name__)

SQL_MAX_ROWS = 1000
SSE_HEARTBEAT_S = 10.0


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def _payload() -> dict[str, Any]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _rows(dataframe) -> dict[str, Any]:
    return {
        "columns": [str(column) for column in dataframe.columns],
        "rows": dataframe_to_rows(dataframe),
        "row_count": len(dataframe),
        "truncated": bool(dataframe.attrs.get("was_truncated", False)),
        "max_rows": SQL_MAX_ROWS,
    }


@api.get("/health")
def health():
    return jsonify(
        status="ok",
        llm=describe_provider(),
        llm_status=check_llm(),
        dataset=bool(datasets.metadata()),
        agents=[agent["id"] for agent in AGENTS],
    )


@lru_cache(maxsize=1)
def _discover_tools() -> tuple[dict[str, Any], ...]:
    return tuple(MCPBIClient.list_tools())


@api.get("/mcp/tools")
def mcp_tools():
    try:
        return jsonify(tools=list(_discover_tools()))
    except Exception as exception:  # noqa: BLE001
        return _error(f"Serveur MCP indisponible : {exception}", 503)


@api.post("/sql")
def sql():
    query = str(_payload().get("query", "")).strip()
    if not query:
        return _error("Saisissez une requête SQL.")
    try:
        meta = datasets.require()
        started = time.perf_counter()
        result = run_sql(query, meta["database_path"], max_rows=SQL_MAX_ROWS)
        elapsed = round((time.perf_counter() - started) * 1000, 1)
    except Exception as exception:  # noqa: BLE001 - message destiné à l'utilisateur
        return _error(str(exception))
    return jsonify(sql=result.attrs.get("validated_sql", query), elapsed_ms=elapsed, **_rows(result))


@api.post("/ask")
def ask():
    question = str(_payload().get("question", "")).strip()
    if not question:
        return _error("Saisissez une question.")
    try:
        meta = datasets.require()
        history = normalize_history(workspace.get("nl_sql_history", []))
        started = time.perf_counter()
        generated_sql = question_to_sql(
            question=question,
            database_path=meta["database_path"],
            table_name=meta.get("table_name", "dataset"),
            conversation_history=history,
        )
        llm_ms = round((time.perf_counter() - started) * 1000, 1)
        result = run_sql(generated_sql, meta["database_path"], max_rows=SQL_MAX_ROWS)
        sql_ms = round((time.perf_counter() - started) * 1000 - llm_ms, 1)
    except Exception as exception:  # noqa: BLE001
        return _error(str(exception))

    history = add_exchange(history, question=question, sql=generated_sql)
    workspace.update(nl_sql_history=history)
    return jsonify(
        question=question,
        sql=generated_sql,
        timings={"llm_ms": llm_ms, "sql_ms": sql_ms},
        history_size=len(history),
        **_rows(result),
    )


@api.post("/ask/reset")
def ask_reset():
    workspace.update(nl_sql_history=None)
    return jsonify(ok=True)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _with_heartbeat(events: Iterator[dict[str, Any]], interval: float) -> Iterator[str]:
    """Relaie les événements et insère un commentaire SSE toutes les ``interval``
    secondes : un appel LLM peut durer une minute sans événement, et les
    proxys (Render, nginx) coupent les connexions silencieuses."""
    channel: queue.Queue = queue.Queue()
    done = object()

    def pump() -> None:
        try:
            for event in events:
                channel.put(event)
        except Exception as exception:  # noqa: BLE001
            channel.put({"type": "error", "message": str(exception)})
        finally:
            channel.put(done)

    threading.Thread(target=pump, name="pipeline-stream", daemon=True).start()
    while True:
        try:
            item = channel.get(timeout=interval)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        if item is done:
            return
        yield _sse(item.get("type", "message"), item)


@api.get("/pipeline/stream")
def pipeline_stream():
    try:
        meta = datasets.require()
    except ValueError as exception:
        return _error(str(exception))

    workspace.workspace_id()  # garantit l'identifiant avant l'envoi des en-têtes

    def generate() -> Iterator[str]:
        yield _sse("topology", {"type": "topology", "agents": AGENTS, "edges": EDGES})
        events = stream_pipeline(
            database_path=meta["database_path"],
            table_name=meta.get("table_name", "dataset"),
            dataset_name=meta.get("original_filename", "dataset"),
        )
        for chunk in _with_heartbeat(events, SSE_HEARTBEAT_S):
            if chunk.startswith("event: complete"):
                try:
                    payload = json.loads(chunk.split("data: ", 1)[1])
                    workspace.update(pipeline_result=payload.get("result"))
                except Exception:  # noqa: BLE001 - la persistance est un bonus
                    log.exception("Impossible d'enregistrer le résultat du pipeline")
            yield chunk

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Agent autonome (couche agentique)
# ---------------------------------------------------------------------------
GOAL_MAX_CHARS = 500


@api.get("/agent/specialists")
def agent_specialists():
    return jsonify(specialists=catalog())


@api.post("/agent/goal")
def agent_goal():
    """Enregistre l'objectif (POST protégé par CSRF) ; le flux SSE le consomme ensuite.

    EventSource ne sait faire que des GET : sans cette étape, n'importe quel
    site tiers pourrait déclencher une exécution coûteuse par un simple lien.
    """
    goal = str(_payload().get("goal", "")).strip()[:GOAL_MAX_CHARS]
    if not goal:
        return _error("Décrivez votre objectif.")
    try:
        datasets.require()
    except ValueError as exception:
        return _error(str(exception))
    run_id = uuid.uuid4().hex
    workspace.update(agent_pending={"run_id": run_id, "goal": goal})
    return jsonify(run_id=run_id)


@api.get("/agent/stream")
def agent_stream():
    pending = workspace.get("agent_pending") or {}
    if not pending or pending.get("run_id") != request.args.get("run"):
        return _error("Exécution inconnue ou déjà consommée.", 404)
    try:
        meta = datasets.require()
    except ValueError as exception:
        return _error(str(exception))
    workspace.update(agent_pending=None)
    thread_id = f"{workspace.workspace_id()}:{meta['database_path']}"

    def generate() -> Iterator[str]:
        events = stream_agent_run(
            goal=pending["goal"],
            database_path=meta["database_path"],
            table_name=meta.get("table_name", "dataset"),
            dataset_name=meta.get("original_filename", "dataset"),
            thread_id=thread_id,
        )
        for chunk in _with_heartbeat(events, SSE_HEARTBEAT_S):
            if chunk.startswith("event: complete"):
                try:
                    payload = json.loads(chunk.split("data: ", 1)[1])
                    workspace.update(agent_result=payload.get("result"))
                except Exception:  # noqa: BLE001
                    log.exception("Impossible d'enregistrer le résultat de l'agent")
            yield chunk

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _agent_thread() -> str | None:
    meta = datasets.metadata()
    return f"{workspace.workspace_id()}:{meta['database_path']}" if meta else None


@api.get("/agent/history")
def agent_history():
    thread = _agent_thread()
    return jsonify(history=conversation(thread) if thread else [])


@api.post("/agent/reset")
def agent_reset():
    thread = _agent_thread()
    if thread:
        reset_memory(thread)
    workspace.update(agent_result=None)
    return jsonify(ok=True)
