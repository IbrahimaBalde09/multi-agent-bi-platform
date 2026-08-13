"""Client MCP de la plateforme BI.

Contrairement à l'ancienne ébauche (voir legacy/agents/mcp/client.py), qui se
contentait de lancer le serveur en sous-processus sans jamais lui parler, ce
client établit une vraie session MCP (protocole JSON-RPC sur stdio) et
appelle les outils exposés par mcp_server.server via ClientSession.call_tool.

Flask étant synchrone, on expose une API synchrone (MCPBIClient) qui pilote
la session asynchrone MCP en interne via asyncio.run(). C'est aussi cette
API que consomment les nœuds du pipeline LangGraph (agents/multi_agent_graph.py).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().parent / "server.py"


class MCPToolError(RuntimeError):
    """Levée quand un outil MCP renvoie une erreur ou un contenu inattendu."""


async def _call_tool_async(tool_name: str, arguments: dict[str, Any]) -> Any:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            result = await session.call_tool(tool_name, arguments=arguments)

            if result.isError:
                message = "\n".join(
                    getattr(block, "text", str(block)) for block in result.content
                )
                raise MCPToolError(f"L'outil MCP « {tool_name} » a échoué : {message}")

            text_blocks = [
                getattr(block, "text", None)
                for block in result.content
                if getattr(block, "text", None)
            ]

            if not text_blocks:
                return None

            try:
                return json.loads(text_blocks[0])
            except json.JSONDecodeError:
                return text_blocks[0]


async def _list_tools_async() -> list[dict[str, Any]]:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            return [
                {"name": tool.name, "description": tool.description}
                for tool in tools.tools
            ]


class MCPBIClient:
    """Wrapper synchrone autour de la session MCP, pour usage dans Flask/LangGraph.

    Chaque appel démarre un serveur MCP éphémère en sous-processus, exécute
    un unique appel d'outil, puis le referme. C'est volontairement simple et
    stateless : adapté à une plateforme BI où chaque action est ponctuelle,
    au prix d'un coût de démarrage à chaque appel (acceptable ici, de l'ordre
    de quelques dizaines de millisecondes).
    """

    @staticmethod
    def call_tool(tool_name: str, **arguments: Any) -> Any:
        return asyncio.run(_call_tool_async(tool_name, arguments))

    @staticmethod
    def list_tools() -> list[dict[str, Any]]:
        return asyncio.run(_list_tools_async())

    @classmethod
    def profile_dataset(cls, database_path: str, table_name: str = "dataset") -> dict[str, Any]:
        return cls.call_tool(
            "profile_active_dataset",
            database_path=database_path,
            table_name=table_name,
        )

    @classmethod
    def get_kpis(cls, database_path: str, table_name: str = "dataset") -> dict[str, Any]:
        return cls.call_tool("get_kpis", database_path=database_path, table_name=table_name)

    @classmethod
    def detect_anomalies(
        cls,
        database_path: str,
        table_name: str = "dataset",
        contamination: float = 0.1,
    ) -> dict[str, Any]:
        return cls.call_tool(
            "detect_dataset_anomalies",
            database_path=database_path,
            table_name=table_name,
            contamination=contamination,
        )

    @classmethod
    def forecast_metric(
        cls,
        database_path: str,
        table_name: str = "dataset",
        metric: str | None = None,
    ) -> dict[str, Any]:
        return cls.call_tool(
            "forecast_dataset_metric",
            database_path=database_path,
            table_name=table_name,
            metric=metric or "",
        )

    @classmethod
    def run_sql(
        cls,
        database_path: str,
        query: str,
        table_name: str = "dataset",
        max_rows: int = 200,
    ) -> dict[str, Any]:
        return cls.call_tool(
            "run_readonly_sql",
            database_path=database_path,
            query=query,
            table_name=table_name,
            max_rows=max_rows,
        )
