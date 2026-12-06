"""Boucle ReAct (Reason + Act) d'un agent spécialiste.

Implémentation explicite plutôt que ``create_react_agent`` : la boucle est
courte, entièrement testable avec un faux modèle, et elle gère les cas
réels des petits modèles locaux :

* appel d'outil renvoyé en JSON dans le texte au lieu du canal ``tool_calls`` ;
* outil inconnu ou arguments invalides : l'erreur est renvoyée au modèle
  comme observation, il peut se corriger ;
* budget d'itérations épuisé : le modèle est sommé de conclure sans outil ;
* outil décisif sauté (prévision, audit, SQL pour un classement) : l'agent est
  relancé avec ``tool_choice`` forcé, puis, s'il s'obstine, l'appel est imposé
  par le code et l'agent conclut à partir du résultat réel ;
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
    nudged: set[str] = set()
    enforced: set[str] = set()
    try:
        bound = model.bind_tools(tools)
        next_model = bound
        for steps in range(1, specialist.max_steps + 1):  # noqa: B007 - steps sert après la boucle
            reply: AIMessage = next_model.invoke(messages)
            next_model = bound
            calls = list(reply.tool_calls or []) or _inline_tool_call(reply, set(by_name))
            if calls and not reply.tool_calls:
                reply = AIMessage(content="", tool_calls=calls)
            messages.append(reply)

            thought = _text(reply)
            if not calls:
                missing = missing_required_tool(task, specialist, by_name, messages)
                if missing and missing not in nudged:
                    # 1. Auto-vérification : l'agent conclut sans la source de vérité
                    #    de son rôle. On le relance, en forçant l'outil si le
                    #    fournisseur le permet (tool_choice).
                    nudged.add(missing)
                    text = nudge_text(missing)
                    emit({"type": "self_check", "agent": specialist.id, "tool": missing, "text": text})
                    messages.append(HumanMessage(text))
                    next_model = _forced(model, tools, missing, bound)
                    continue
                if missing and missing not in enforced:
                    # 2. Toujours rien : l'appel est imposé par le code, puis l'agent
                    #    conclut à partir du résultat réel.
                    enforced.add(missing)
                    if _enforce(model, missing, by_name, messages, specialist, emit):
                        continue
                return _done(specialist, thought, steps, used_llm=True)
            if thought:
                emit({"type": "thought", "agent": specialist.id, "text": thought[:600]})

            for call in calls:
                messages.append(_tool_message(by_name, call))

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
TOOL_NUDGE = (
    "Vérification : tu conclus sans avoir appelé {tool}, la source de vérité de ton rôle. "
    "Appelle {tool} maintenant, puis conclus uniquement à partir de son résultat."
)
SQL_ONLY = (
    "Écris uniquement la requête SQL (SQLite, lecture seule, SELECT) qui répond à ta mission, "
    "dans un bloc ```sql```, sans aucune explication. Utilise les noms exacts de la table et des colonnes."
)
CONCLUDE = "Voici le résultat de l'appel. Conclus maintenant, sans outil, uniquement à partir de ces données."

_NEEDS_SQL = re.compile(
    r"\btop\b|\bles \d+\b|plus (?:de|gros|grand|fort|élevé)|moins (?:de|élevé)|classement|meilleur|pire|"
    r"répartition|\bpar\s+\w+",
    re.IGNORECASE,
)
_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.+?)```", re.DOTALL | re.IGNORECASE)
_SQL_BARE = re.compile(r"\b((?:WITH|SELECT)\b.+?)(?:;|$)", re.DOTALL | re.IGNORECASE)


def nudge_text(tool: str) -> str:
    return SQL_NUDGE if tool == "run_readonly_sql" else TOOL_NUDGE.format(tool=tool)


def _called(messages: list[BaseMessage]) -> set[str]:
    """Outils appelés **avec succès** : une requête SQL en erreur ne compte pas."""
    succeeded = {m.tool_call_id for m in messages if isinstance(m, ToolMessage) and m.status != "error"}
    return {
        call["name"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls or []
        if call["id"] in succeeded
    }


def missing_required_tool(
    task: str, specialist: Specialist, by_name: dict[str, Any], messages: list[BaseMessage]
) -> str | None:
    """Outil décisif que l'agent n'a pas encore appelé, ou ``None``.

    * l'outil requis par le rôle (``Specialist.required_tools``, l'un d'eux suffit) ;
    * ``run_readonly_sql`` quand la mission demande un classement ou un agrégat
      par catégorie : sans requête, l'association entité → valeur est inventée.
    """
    called = _called(messages)
    required = [name for name in specialist.required_tools if name in by_name]
    if required and not called & set(required):
        return required[0]
    if "run_readonly_sql" in by_name and _NEEDS_SQL.search(task) and "run_readonly_sql" not in called:
        return "run_readonly_sql"
    return None


def _forced(model: Any, tools: list[StructuredTool], name: str, default: Any) -> Any:
    """Modèle lié avec ``tool_choice`` imposé (Groq/OpenAI ; Ollama l'ignore)."""
    try:
        return model.bind_tools(tools, tool_choice=name)
    except Exception:  # noqa: BLE001 - fournisseur sans tool_choice
        return default


def extract_sql(text: str) -> str | None:
    match = _SQL_BLOCK.search(text) or _SQL_BARE.search(text)
    if not match:
        return None
    sql = match.group(1).strip().rstrip(";").strip()
    return sql if re.match(r"(?is)^\s*(with|select)\b", sql) else None


def _append_call(
    by_name: dict[str, StructuredTool], messages: list[BaseMessage], name: str, args: dict[str, Any]
) -> None:
    call = {"name": name, "args": args, "id": f"forced-{uuid.uuid4().hex[:8]}"}
    messages.append(AIMessage(content="", tool_calls=[call]))
    messages.append(_tool_message(by_name, call))


def _enforce(
    model: Any,
    name: str,
    by_name: dict[str, StructuredTool],
    messages: list[BaseMessage],
    specialist: Specialist,
    emit: Emit,
) -> bool:
    """Exécute l'outil décisif à la place du modèle. Retourne False si impossible.

    Les outils d'analyse se contentent du contexte injecté. Pour SQL, le modèle
    n'a qu'à *écrire* la requête en texte libre, ce que les petits modèles font
    bien mieux qu'un appel de fonction ; le serveur MCP la valide (lecture seule).
    """
    args: dict[str, Any] = {}
    if name == "run_readonly_sql":
        if "describe_schema" in by_name and "describe_schema" not in _called(messages):
            _append_call(by_name, messages, "describe_schema", {})
        sql = extract_sql(_text(model.invoke([*messages, HumanMessage(SQL_ONLY)])))
        if not sql:
            return False
        args = {"query": sql}
    emit({"type": "enforced_tool", "agent": specialist.id, "tool": name, "arguments": args})
    _append_call(by_name, messages, name, args)
    messages.append(HumanMessage(CONCLUDE))
    return True


def _tool_message(by_name: dict[str, StructuredTool], call: dict[str, Any]) -> ToolMessage:
    content = _execute(by_name, call)
    failed = content.startswith("Erreur") or '>{"error":' in content
    return ToolMessage(content, tool_call_id=call["id"], status="error" if failed else "success")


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
