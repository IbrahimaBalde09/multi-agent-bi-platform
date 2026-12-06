"""Client MCP de la plateforme BI.

Deux façons de parler au serveur MCP (mcp_server/server.py) :

``MCPSession`` — session **persistante** (recommandée)
    Un seul sous-processus serveur pour toute une série d'appels. La session
    asynchrone MCP vit dans une boucle asyncio dédiée, sur un thread démon ;
    les appels synchrones (Flask, nœuds LangGraph) y sont soumis via
    ``asyncio.run_coroutine_threadsafe``. Le protocole JSON-RPC multiplexant
    les requêtes par identifiant, plusieurs agents exécutés **en parallèle**
    peuvent partager la même session sans verrou.

    >>> with MCPSession() as mcp:
    ...     kpis = mcp.get_kpis(database_path)
    ...     anomalies = mcp.detect_anomalies(database_path)

``MCPBIClient`` — appels ponctuels (API historique, conservée)
    Chaque appel ouvre une session éphémère, exécute un outil, puis la ferme.
    Pratique pour un appel isolé, coûteux en série (un démarrage de
    sous-processus Python par appel).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().parent / "server.py"
DEFAULT_TOOL_TIMEOUT_S = 120.0
STARTUP_TIMEOUT_S = 60.0


class MCPToolError(RuntimeError):
    """Levée quand un outil MCP renvoie une erreur ou un contenu inattendu."""


def _server_parameters() -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])


def _decode_result(tool_name: str, result: Any) -> Any:
    """Convertit un CallToolResult MCP en objet Python (dict, list, str...)."""
    if result.isError:
        message = "\n".join(getattr(block, "text", str(block)) for block in result.content)
        raise MCPToolError(f"L'outil MCP « {tool_name} » a échoué : {message}")

    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        # FastMCP enveloppe les retours non-dict dans {"result": ...}
        if set(structured) == {"result"}:
            return structured["result"]
        return structured

    text_blocks = [block.text for block in result.content if getattr(block, "text", None)]
    if not text_blocks:
        return None
    try:
        return json.loads(text_blocks[0])
    except json.JSONDecodeError:
        return text_blocks[0]


class _ToolsMixin:
    """Raccourcis typés vers les outils exposés par mcp_server.server."""

    def call_tool(self, tool_name: str, **arguments: Any) -> Any:  # pragma: no cover - abstrait
        raise NotImplementedError

    def profile_dataset(self, database_path: str, table_name: str = "dataset") -> dict[str, Any]:
        return self.call_tool("profile_active_dataset", database_path=database_path, table_name=table_name)

    def get_kpis(self, database_path: str, table_name: str = "dataset") -> dict[str, Any]:
        return self.call_tool("get_kpis", database_path=database_path, table_name=table_name)

    def detect_anomalies(
        self, database_path: str, table_name: str = "dataset", contamination: float | None = None
    ) -> dict[str, Any]:
        return self.call_tool(
            "detect_dataset_anomalies",
            database_path=database_path,
            table_name=table_name,
            **({"contamination": contamination} if contamination else {}),
        )

    def forecast_metric(
        self, database_path: str, table_name: str = "dataset", metric: str | None = None
    ) -> dict[str, Any]:
        return self.call_tool(
            "forecast_dataset_metric",
            database_path=database_path,
            table_name=table_name,
            metric=metric or "",
        )

    def run_sql(
        self, database_path: str, query: str, table_name: str = "dataset", max_rows: int = 200
    ) -> dict[str, Any]:
        return self.call_tool(
            "run_readonly_sql",
            database_path=database_path,
            query=query,
            table_name=table_name,
            max_rows=max_rows,
        )


class MCPSession(_ToolsMixin):
    """Session MCP persistante, utilisable depuis du code synchrone et multi-thread."""

    def __init__(self, tool_timeout: float = DEFAULT_TOOL_TIMEOUT_S) -> None:
        self._tool_timeout = tool_timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-session", daemon=True)
        self._session: ClientSession | None = None
        self._ready: Future[None] = Future()
        self._shutdown: asyncio.Event | None = None
        self._runner: Future[None] | None = None
        self._lock = threading.Lock()
        self.call_count = 0

    # -- cycle de vie -------------------------------------------------------
    def start(self) -> MCPSession:
        self._thread.start()
        self._runner = asyncio.run_coroutine_threadsafe(self._run(), self._loop)
        try:
            self._ready.result(timeout=STARTUP_TIMEOUT_S)
        except Exception as exception:
            self.close()
            raise MCPToolError(f"Impossible de démarrer le serveur MCP : {exception}") from exception
        return self

    async def _run(self) -> None:
        # Les context managers anyio de stdio_client doivent être ouverts ET
        # fermés dans la même tâche : toute la durée de vie de la session
        # tient donc dans cette unique coroutine.
        self._shutdown = asyncio.Event()
        try:
            async with stdio_client(_server_parameters()) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set_result(None)
                    await self._shutdown.wait()
        except Exception as exception:  # noqa: BLE001 - remonté au démarrage
            if not self._ready.done():
                self._ready.set_exception(exception)
        finally:
            self._session = None

    def close(self) -> None:
        if self._shutdown is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._shutdown.set)
        if self._runner is not None:
            with contextlib.suppress(Exception):  # fermeture best effort
                self._runner.result(timeout=10)
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        if not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()

    def __enter__(self) -> MCPSession:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- appels -------------------------------------------------------------
    def _submit(self, coroutine_factory, label: str) -> Any:
        session = self._session
        if session is None:
            raise MCPToolError("La session MCP n'est pas ouverte.")
        future = asyncio.run_coroutine_threadsafe(coroutine_factory(session), self._loop)
        try:
            return future.result(timeout=self._tool_timeout)
        except FutureTimeoutError as exception:
            future.cancel()
            raise MCPToolError(f"« {label} » n'a pas répondu en {self._tool_timeout:.0f} s.") from exception

    def call_tool(self, tool_name: str, **arguments: Any) -> Any:
        result = self._submit(lambda session: session.call_tool(tool_name, arguments=arguments), tool_name)
        with self._lock:
            self.call_count += 1
        return _decode_result(tool_name, result)

    def list_tools(self) -> list[dict[str, Any]]:
        tools = self._submit(lambda session: session.list_tools(), "list_tools")
        return [{"name": tool.name, "description": tool.description} for tool in tools.tools]

    def list_tool_specs(self) -> list[dict[str, Any]]:
        """Outils avec leur schéma d'entrée JSON (pour le *function calling*)."""
        tools = self._submit(lambda session: session.list_tools(), "list_tools")
        return [
            {"name": tool.name, "description": tool.description or "", "input_schema": tool.inputSchema}
            for tool in tools.tools
        ]


class _EphemeralClient(_ToolsMixin):
    """Une session MCP par appel (API historique)."""

    def call_tool(self, tool_name: str, **arguments: Any) -> Any:
        with MCPSession() as session:
            return session.call_tool(tool_name, **arguments)

    def list_tools(self) -> list[dict[str, Any]]:
        with MCPSession() as session:
            return session.list_tools()


_ephemeral = _EphemeralClient()


class MCPBIClient:
    """Façade statique historique : un sous-processus MCP par appel.

    Conservée pour compatibilité. Pour plusieurs appels successifs, préférez
    ``MCPSession`` (un seul sous-processus pour toute la série).
    """

    call_tool = staticmethod(_ephemeral.call_tool)
    list_tools = staticmethod(_ephemeral.list_tools)
    profile_dataset = staticmethod(_ephemeral.profile_dataset)
    get_kpis = staticmethod(_ephemeral.get_kpis)
    detect_anomalies = staticmethod(_ephemeral.detect_anomalies)
    forecast_metric = staticmethod(_ephemeral.forecast_metric)
    run_sql = staticmethod(_ephemeral.run_sql)
