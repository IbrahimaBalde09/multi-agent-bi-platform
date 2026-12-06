"""Boucle ReAct (Reason + Act) d'un agent spécialiste.

Implémentation explicite plutôt que ``create_react_agent`` : la boucle est
courte, entièrement testable avec un faux modèle, et elle gère les cas
réels des petits modèles locaux :

* appel d'outil renvoyé en JSON dans le texte au lieu du canal ``tool_calls`` ;
* outil inconnu ou arguments invalides : l'erreur est renvoyée au modèle
  comme observation, il peut se corriger ;
* budget d'itérations épuisé : le modèle est sommé de conclure sans outil ;
* modèle indisponible : exécution déterministe des outils par défaut.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from agents.agentic.guardrails import SECURITY_NOTICE
from agents.agentic.specialists import Specialist
from agents.agentic.tools import ToolBudgetExceeded

Emit = Callable[[dict[str, Any]], None]

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _inline_tool_call(message: AIMessage, tool_names: set[str]) -> list[dict[str, Any]]:
    """Récupère un appel d'outil écrit en JSON dans le texte (fréquent avec les petits modèles)."""
    content = message.content if isinstance(message.content, str) else ""
    match = _JSON_BLOCK.search(content)
    if not match:
        return []
    try:
        payload = json.loads(match.group())
    except json.JSONDecodeError:
        return []
    name = payload.get("name") or payload.get("tool")
    arguments = payload.get("arguments") or payload.get("parameters") or payload.get("args") or {}
    if name in tool_names and isinstance(arguments, dict):
        return [{"name": name, "args": arguments, "id": f"inline-{uuid.uuid4().hex[:8]}"}]
    return []


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content or "").strip()


def run_react_agent(
    model: Any,
    specialist: Specialist,
    task: str,
    tools: list[StructuredTool],
    emit: Emit,
    memory: str = "",
) -> dict[str, Any]:
    """Exécute un spécialiste jusqu'à sa conclusion. Ne lève jamais d'exception."""
    by_name = {tool.name: tool for tool in tools}
    messages: list[BaseMessage] = [
        SystemMessage(f"{specialist.system_prompt}\n\n{SECURITY_NOTICE}"),
        HumanMessage(
            (f"Contexte des échanges précédents :\n{memory}\n\n" if memory else "") + f"Ta mission : {task}"
        ),
    ]
    steps = 0
    nudged = False
    try:
        bound = model.bind_tools(tools)
        for steps in range(1, specialist.max_steps + 1):  # noqa: B007 - steps sert après la boucle
            reply: AIMessage = bound.invoke(messages)
            calls = list(reply.tool_calls or []) or _inline_tool_call(reply, set(by_name))
            if calls and not reply.tool_calls:
                reply = AIMessage(content="", tool_calls=calls)
            messages.append(reply)

            thought = _text(reply)
            if not calls:
                if not nudged and _skipped_required_sql(task, by_name, messages):
                    # Auto-vérification : un classement sans requête SQL est presque
                    # toujours inventé (observé avec les petits modèles locaux).
                    nudged = True
                    emit({"type": "self_check", "agent": specialist.id, "text": SQL_NUDGE})
                    messages.append(HumanMessage(SQL_NUDGE))
                    continue
                return _done(specialist, thought, steps, used_llm=True)
            if thought:
                emit({"type": "thought", "agent": specialist.id, "text": thought[:600]})

            for call in calls:
                messages.append(ToolMessage(_execute(by_name, call), tool_call_id=call["id"]))

        # Itérations épuisées : on exige une conclusion sans outil.
        messages.append(HumanMessage("Nombre d'étapes maximal atteint. Conclus maintenant, sans outil."))
        final = model.invoke(messages)
        return _done(specialist, _text(final), steps, used_llm=True)
    except Exception as exception:  # noqa: BLE001 - dégradation gracieuse
        emit({"type": "fallback", "agent": specialist.id, "reason": str(exception)[:300]})
        return _fallback(specialist, by_name, str(exception))


SQL_NUDGE = (
    "Vérification : ta mission demande un classement ou un agrégat par catégorie, mais tu n'as "
    "exécuté aucune requête run_readonly_sql. Exécute la requête SQL adaptée, puis conclus "
    "uniquement à partir de son résultat."
)
_NEEDS_SQL = re.compile(
    r"\btop\b|\bles \d+\b|plus (?:de|gros|grand|fort|élevé)|moins (?:de|élevé)|classement|meilleur|pire|"
    r"répartition|\bpar\s+\w+",
    re.IGNORECASE,
)


def _skipped_required_sql(task: str, by_name: dict[str, StructuredTool], messages: list[BaseMessage]) -> bool:
    if "run_readonly_sql" not in by_name or not _NEEDS_SQL.search(task):
        return False
    return not any(
        call["name"] == "run_readonly_sql"
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls or []
    )


def _execute(by_name: dict[str, StructuredTool], call: dict[str, Any]) -> str:
    tool = by_name.get(call["name"])
    if tool is None:
        return f"Erreur : outil « {call['name']} » inconnu. Outils disponibles : {', '.join(by_name)}."
    try:
        return str(tool.invoke(call.get("args") or {}))
    except ToolBudgetExceeded as exception:
        return f"Erreur : {exception}"
    except Exception as exception:  # noqa: BLE001 - arguments invalides, etc.
        return f"Erreur d'appel de {call['name']} : {exception}. Corrige les arguments."


def _done(specialist: Specialist, findings: str, steps: int, used_llm: bool, error: str | None = None):
    return {
        "agent": specialist.id,
        "label": specialist.label,
        "findings": findings or "Aucun constat produit.",
        "steps": steps,
        "used_llm": used_llm,
        "error": error,
    }


def _fallback(specialist: Specialist, by_name: dict[str, StructuredTool], error: str) -> dict[str, Any]:
    """Sans LLM : exécute les outils par défaut et résume leurs résultats."""
    from agents.agentic.summaries import summarize_tool_result

    parts: list[str] = []
    for name in specialist.default_tools:
        tool = by_name.get(name)
        if tool is None:
            continue
        try:
            ok, value = tool.metadata["raw"]()  # type: ignore[index]
        except ToolBudgetExceeded as exception:
            ok, value = False, str(exception)
        parts.append(summarize_tool_result(name, value) if ok else f"- {name} : échec ({value}).")
    findings = "\n".join(parts) or "Aucun résultat."
    return _done(specialist, findings, steps=0, used_llm=False, error=error)
