"""Adaptateur MCP → outils LangChain, avec contexte injecté et budget.

Les outils ne sont **pas** codés en dur : ils sont découverts sur le serveur
MCP (``list_tools``), et leur schéma JSON devient le schéma de *function
calling* présenté au modèle. Ajouter un outil au serveur MCP le rend
immédiatement disponible aux agents (s'il figure dans leur liste
d'autorisations, voir ``specialists.py``).

Les paramètres de contexte (``database_path``, ``table_name``) sont retirés
du schéma vu par le modèle et injectés à l'exécution : le modèle ne peut
pas viser une autre base que le dataset actif, et il a moins de paramètres
à remplir correctement.
"""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool

from agents.agentic.guardrails import render_observation

CONTEXT_PARAMS = ("database_path", "table_name")


class ToolBudgetExceeded(RuntimeError):
    """Le budget global d'appels d'outils de l'exécution est épuisé."""


@dataclass
class ToolCallRecord:
    agent: str
    tool: str
    arguments: dict[str, Any]
    ok: bool
    duration_ms: float
    result: Any = None
    error: str | None = None


@dataclass
class ToolContext:
    """Contexte partagé par tous les outils d'une exécution agentique."""

    session: Any  # MCPSession (ou une fausse session en test)
    database_path: str
    table_name: str = "dataset"
    max_calls: int = 24
    calls: list[ToolCallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reserve(self) -> None:
        with self._lock:
            if len(self.calls) >= self.max_calls:
                raise ToolBudgetExceeded(
                    f"Budget de {self.max_calls} appels d'outils atteint : concluez avec les données obtenues."
                )
            # Réserve la place tout de suite (agents parallèles).
            self.calls.append(None)  # type: ignore[arg-type]

    def record(self, record: ToolCallRecord) -> None:
        with self._lock:
            index = self.calls.index(None)
            self.calls[index] = record

    def evidence(self) -> list[Any]:
        """Résultats bruts des appels réussis : base du contrôle d'ancrage."""
        return [call.result for call in self.calls if call is not None and call.ok]


def _public_schema(input_schema: dict[str, Any]) -> dict[str, Any]:
    schema = copy.deepcopy(input_schema or {"type": "object", "properties": {}})
    schema.setdefault("type", "object")
    properties = schema.setdefault("properties", {})
    for name in CONTEXT_PARAMS:
        properties.pop(name, None)
    schema["required"] = [name for name in schema.get("required", []) if name not in CONTEXT_PARAMS]
    schema.pop("title", None)
    return schema


def build_tools(
    specs: list[dict[str, Any]],
    context: ToolContext,
    agent_name: str,
    allowed: set[str] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> list[StructuredTool]:
    """Construit les outils LangChain d'un agent à partir des specs MCP."""
    emit = on_event or (lambda _event: None)
    tools: list[StructuredTool] = []

    for spec in specs:
        name = spec["name"]
        if allowed is not None and name not in allowed:
            continue
        accepts_context = set(CONTEXT_PARAMS) & set((spec.get("input_schema") or {}).get("properties", {}))

        def _raw(_tool_name: str = name, _ctx_params: set[str] = accepts_context, **arguments: Any):
            """Appelle l'outil MCP ; retourne (ok, résultat brut ou message d'erreur)."""
            context.reserve()
            injected = {"database_path": context.database_path, "table_name": context.table_name}
            full_args = {**arguments, **{k: v for k, v in injected.items() if k in _ctx_params}}
            emit({"type": "tool_call", "agent": agent_name, "tool": _tool_name, "arguments": arguments})
            started = time.perf_counter()
            try:
                result = context.session.call_tool(_tool_name, **full_args)
                ok, error = True, None
            except Exception as exception:  # noqa: BLE001 - renvoyé au modèle comme observation
                result, ok, error = None, False, str(exception)
            elapsed = round((time.perf_counter() - started) * 1000, 1)
            context.record(ToolCallRecord(agent_name, _tool_name, arguments, ok, elapsed, result, error))
            emit(
                {
                    "type": "tool_result",
                    "agent": agent_name,
                    "tool": _tool_name,
                    "ok": ok,
                    "duration_ms": elapsed,
                    "preview": render_observation(_tool_name, result if ok else {"error": error})[:400],
                }
            )
            return ok, (result if ok else error)

        def _call(_raw=_raw, _tool_name: str = name, **arguments: Any) -> str:
            ok, value = _raw(**arguments)
            return render_observation(_tool_name, value if ok else {"error": value})

        tools.append(
            StructuredTool.from_function(
                func=_call,
                name=name,
                description=(spec.get("description") or name).strip(),
                args_schema=_public_schema(spec.get("input_schema") or {}),
                metadata={"raw": _raw},
            )
        )
    return tools
