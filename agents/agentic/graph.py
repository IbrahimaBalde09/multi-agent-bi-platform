"""Graphe agentique : superviseur → spécialistes ReAct (parallèles) → synthèse ⇄ critique.

::

                         ┌─▶ analyste_kpi ────┐
    START ─▶ planner ────┼─▶ auditeur_qualite ┼─▶ synthesizer ─▶ critic ─▶ END
       (choix dynamique) └─▶ previsionniste ──┘        ▲            │
                                                       └─ révision ─┘

* ``planner`` (superviseur) choisit **quels** spécialistes mobiliser et leur
  rédige une consigne, selon l'objectif et la mémoire de la conversation.
  Les spécialistes non pertinents ne sont pas lancés.
* Chaque spécialiste est un agent ReAct qui choisit ses outils MCP.
* ``critic`` contrôle l'ancrage des chiffres (déterministe) et, si le LLM
  est disponible, la pertinence de la réponse ; il renvoie la synthèse en
  révision au plus ``MAX_REVISIONS`` fois.

Les dépendances d'exécution (modèle, session MCP, schémas d'outils) passent
par ``config["configurable"]`` : le graphe reste pur et testable.
"""

from __future__ import annotations

import contextlib
import json
import operator
import re
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents.agentic.guardrails import SECURITY_NOTICE, check_grounding
from agents.agentic.react import _text, run_react_agent
from agents.agentic.specialists import SPECIALISTS, catalog
from agents.agentic.tools import ToolContext, build_tools

MAX_REVISIONS = 1
MEMORY_TURNS = 3


RESET = "__reset__"


def _resettable(left: list | None, right: list | None) -> list:
    """Reducer « ajout » ; une liste commençant par ``RESET`` repart de zéro (début de tour)."""
    right = right or []
    if right and right[0] == RESET:
        return list(right[1:])
    return (left or []) + right


class AgentState(TypedDict, total=False):
    goal: str
    dataset_name: str
    history: Annotated[list[dict[str, str]], operator.add]  # mémoire entre les tours
    plan: list[dict[str, str]]
    plan_rationale: str
    findings: Annotated[list[dict[str, Any]], _resettable]
    errors: Annotated[list[str], _resettable]
    draft: str
    draft_used_llm: bool
    critique: dict[str, Any]
    revisions: int
    final_answer: str
    grounding: dict[str, Any]


# ---------------------------------------------------------------------------
# Outils de nœud
# ---------------------------------------------------------------------------
def _emit(event: dict[str, Any]) -> None:
    with contextlib.suppress(Exception):
        get_stream_writer()({**event, "ts": time.time()})


def _runtime(config: RunnableConfig) -> dict[str, Any]:
    return config.get("configurable") or {}


def memory_digest(history: list[dict[str, str]] | None) -> str:
    turns = (history or [])[-MEMORY_TURNS:]
    return "\n".join(
        f"- Question : {turn['goal']}\n  Réponse (extrait) : {turn['answer'][:500]}" for turn in turns
    )


def _parse_json(text: str) -> Any:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Superviseur
# ---------------------------------------------------------------------------
_ROUTING = {
    "auditeur_qualite": r"qualit|manquant|doublon|anomal|aberr|fiab|erreur|incoh|propre|nettoy|"
    r"probl[èe]me|commentaire|suspect",
    "previsionniste": r"pr[ée]vi|tendance|futur|prochain|[ée]volution|projection|croissance|saison",
    # « chiffre d'affaires » ou « ventes » désignent une métrique, pas une intention :
    # ils ne suffisent pas à mobiliser l'analyste.
    "analyste_kpi": r"kpi|indicateur|total|top|meilleur|pire|plus de|r[ée]partition|r[ée]gion|"
    r"produit|client|moyenne|combien|classement|segment|performance|liste|\bpar\s+\w+",
}
# Bornes de mots : « rapportent » ou « toutes les régions » ne sont pas des demandes globales.
_GLOBAL = (
    r"analyse compl|vue d.ensemble|\brapports?\b|\bsynth[èe]se\b|\br[ée]sum[ée]\b|"
    r"\bdiagnostic\b|audit complet|\btout\b"
)


def heuristic_plan(goal: str) -> list[dict[str, str]]:
    """Routage par mots-clés (sans LLM, ou si le plan du LLM est inexploitable)."""
    lowered = goal.lower()
    if re.search(_GLOBAL, lowered):
        chosen = list(SPECIALISTS)
    else:
        chosen = [agent for agent, pattern in _ROUTING.items() if re.search(pattern, lowered)]
    chosen = chosen or ["analyste_kpi"]
    return [{"agent": agent, "task": goal} for agent in SPECIALISTS if agent in chosen]


def _validate_plan(raw: Any, goal: str) -> list[dict[str, str]]:
    steps = raw.get("steps") if isinstance(raw, dict) else None
    plan: list[dict[str, str]] = []
    seen: set[str] = set()
    for step in steps or []:
        if not isinstance(step, dict):
            continue
        agent = str(step.get("agent", "")).strip()
        if agent in SPECIALISTS and agent not in seen:
            seen.add(agent)
            plan.append({"agent": agent, "task": str(step.get("task") or goal)[:600]})
    return plan


_PLANNER_PROMPT = """Tu es le superviseur d'une équipe d'agents de business intelligence.
Ton rôle : décider quels spécialistes mobiliser pour répondre à l'objectif, et rédiger pour
chacun une consigne précise. Ne mobilise que les spécialistes utiles (1 à 3) : le prévisionniste seulement si
l'objectif porte sur l'évolution dans le temps ou le futur, l'auditeur qualité seulement
si la fiabilité des données est en jeu.

Spécialistes disponibles :
{catalog}

Réponds UNIQUEMENT avec un objet JSON de la forme :
{{"rationale": "pourquoi ce plan, en une phrase",
  "steps": [{{"agent": "<id>", "task": "consigne précise pour cet agent"}}]}}"""


def planner_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    _emit({"type": "agent_start", "agent": "planner"})
    goal = state["goal"]
    model = _runtime(config).get("model")
    rationale, plan, errors = "", [], []

    if model is not None:
        catalog_text = "\n".join(f"- {s['id']} : {s['mission']}" for s in catalog())
        memory = memory_digest(state.get("history"))
        try:
            reply = model.invoke(
                [
                    SystemMessage(_PLANNER_PROMPT.format(catalog=catalog_text)),
                    HumanMessage(
                        (f"Échanges précédents :\n{memory}\n\n" if memory else "")
                        + f"Jeu de données : {state.get('dataset_name', 'dataset')}\nObjectif : {goal}"
                    ),
                ]
            )
            raw = _parse_json(_text(reply))
            plan = _validate_plan(raw, goal)
            rationale = str((raw or {}).get("rationale", ""))[:400]
        except Exception as exception:  # noqa: BLE001
            errors.append(f"[planner] {exception}")

    if not plan:
        plan = heuristic_plan(goal)
        rationale = (
            rationale or "Plan établi par routage sur mots-clés (modèle indisponible ou plan invalide)."
        )

    _emit({"type": "plan", "agent": "planner", "rationale": rationale, "steps": plan})
    return {
        "plan": plan,
        "plan_rationale": rationale,
        "findings": [RESET],  # remise à zéro pour ce tour
        "errors": [RESET, *errors],
        "draft": "",
        "critique": {},
        "revisions": 0,
        "final_answer": "",
        "grounding": {},
    }


def dispatch(state: AgentState) -> list[Send]:
    """Arête conditionnelle : un ``Send`` par spécialiste planifié (exécution parallèle)."""
    memory = memory_digest(state.get("history"))
    return [
        Send("specialist", {"agent": step["agent"], "task": step["task"], "memory": memory})
        for step in state["plan"]
    ]


# ---------------------------------------------------------------------------
# Spécialistes
# ---------------------------------------------------------------------------
def specialist_node(payload: dict[str, str], config: RunnableConfig) -> dict[str, Any]:
    runtime = _runtime(config)
    specialist = SPECIALISTS[payload["agent"]]
    context: ToolContext = runtime["context"]
    _emit({"type": "agent_start", "agent": specialist.id, "task": payload["task"]})
    started = time.perf_counter()

    tools = build_tools(
        runtime["tool_specs"], context, specialist.id, allowed=set(specialist.allowed_tools), on_event=_emit
    )
    result = run_react_agent(
        runtime.get("model") or _Unavailable(),
        specialist,
        payload["task"],
        tools,
        emit=_emit,
        memory=payload.get("memory", ""),
    )
    result["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
    result["task"] = payload["task"]
    _emit(
        {
            "type": "agent_done",
            **{k: result[k] for k in ("agent", "findings", "steps", "used_llm", "duration_ms")},
        }
    )
    return {"findings": [result]}


class _Unavailable:
    """Modèle factice : déclenche le mode dégradé du spécialiste."""

    def bind_tools(self, _tools):
        raise RuntimeError("modèle de langage indisponible")


# ---------------------------------------------------------------------------
# Synthèse et critique
# ---------------------------------------------------------------------------
_SYNTH_PROMPT = """Tu es le rédacteur en chef d'une équipe de business intelligence.
À partir des constats des agents spécialistes, rédige la réponse finale à l'objectif.

Règles :
- Réponds d'abord directement à l'objectif.
- N'utilise QUE des chiffres présents dans les constats ; n'en calcule pas de nouveaux.
- Markdown, en français, 250 mots maximum, avec les sections :
  ## Réponse
  ## Constats clés
  ## Recommandations
  ## Limites"""


def _findings_block(findings: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"### {f['label']}\nMission : {f.get('task', '')}\n{f['findings']}" for f in findings)


def deterministic_synthesis(goal: str, findings: list[dict[str, Any]]) -> str:
    sections = "\n\n".join(f"### {f['label']}\n{f['findings']}" for f in findings)
    return (
        f"## Réponse\nConstats produits par les agents pour « {goal} » "
        "(rédaction automatique : modèle de langage indisponible).\n\n"
        f"## Constats clés\n{sections}\n\n"
        "## Limites\nSynthèse non rédigée par le modèle : les constats sont présentés tels quels."
    )


def synthesizer_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    _emit({"type": "agent_start", "agent": "synthesizer", "revision": state.get("revisions", 0)})
    model = _runtime(config).get("model")
    findings = sorted(state.get("findings") or [], key=lambda f: list(SPECIALISTS).index(f["agent"]))
    critique = state.get("critique") or {}

    if model is not None and any(f.get("used_llm") for f in findings):
        feedback = ""
        if critique.get("issues"):
            feedback = (
                "\n\nTon brouillon précédent a été rejeté par le critique pour ces raisons :\n"
                + "\n".join(f"- {issue}" for issue in critique["issues"])
                + f"\n\nBrouillon rejeté :\n{state.get('draft', '')}\n\nCorrige-le."
            )
        try:
            reply = model.invoke(
                [
                    SystemMessage(f"{_SYNTH_PROMPT}\n\n{SECURITY_NOTICE}"),
                    HumanMessage(
                        f"Objectif : {state['goal']}\n\nConstats des agents :\n{_findings_block(findings)}{feedback}"
                    ),
                ]
            )
            draft = _text(reply)
            if draft:
                _emit({"type": "draft", "agent": "synthesizer", "text": draft})
                return {"draft": draft, "draft_used_llm": True}
        except Exception as exception:  # noqa: BLE001
            _emit({"type": "fallback", "agent": "synthesizer", "reason": str(exception)[:300]})

    draft = deterministic_synthesis(state["goal"], findings)
    _emit({"type": "draft", "agent": "synthesizer", "text": draft})
    return {"draft": draft, "draft_used_llm": False}


_CRITIC_PROMPT = """Tu es le critique qualité d'une équipe BI. Vérifie que la réponse :
1) répond réellement à l'objectif ; 2) ne contredit pas les constats ; 3) propose des
recommandations actionnables. Réponds UNIQUEMENT en JSON :
{"approved": true|false, "issues": ["problème précis", ...]}"""


def critic_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    _emit({"type": "agent_start", "agent": "critic"})
    runtime = _runtime(config)
    context: ToolContext = runtime["context"]
    draft = state.get("draft", "")
    revisions = state.get("revisions", 0)

    grounding = check_grounding(draft, context.evidence())
    issues: list[str] = []
    if grounding.ungrounded:
        issues.append(
            "Chiffres introuvables dans les résultats d'outils (à supprimer ou corriger) : "
            + ", ".join(grounding.ungrounded[:10])
        )
    if grounding.misattributed:
        issues.append(
            "Valeurs attribuées à la mauvaise entité (les résultats d'outils associent ces entités "
            "à d'autres valeurs) : " + ", ".join(grounding.misattributed[:10])
        )

    model = runtime.get("model")
    if model is not None and state.get("draft_used_llm"):
        try:
            reply = model.invoke(
                [
                    SystemMessage(_CRITIC_PROMPT),
                    HumanMessage(
                        f"Objectif : {state['goal']}\n\nConstats :\n{_findings_block(state.get('findings') or [])}"
                        f"\n\nRéponse à évaluer :\n{draft}"
                    ),
                ]
            )
            verdict = _parse_json(_text(reply)) or {}
            if verdict.get("approved") is False:
                issues += [str(issue) for issue in verdict.get("issues") or []][:5]
        except Exception as exception:  # noqa: BLE001 - la critique LLM est un bonus
            _emit({"type": "fallback", "agent": "critic", "reason": str(exception)[:300]})

    can_revise = bool(issues) and revisions < MAX_REVISIONS and state.get("draft_used_llm")
    critique = {"approved": not issues, "issues": issues, "will_revise": bool(can_revise)}
    _emit({"type": "critique", "agent": "critic", **critique, "grounding": grounding.as_dict()})

    if can_revise:
        return {"critique": critique, "revisions": revisions + 1, "grounding": grounding.as_dict()}

    final = draft
    suspicious = grounding.ungrounded[:10] + grounding.misattributed[:10]
    if suspicious:
        final += (
            "\n\n> **Contrôle d'ancrage** : ces valeurs n'ont pas pu être rapprochées des résultats "
            f"d'outils et sont à vérifier : {', '.join(suspicious)}."
        )
    _emit({"type": "final", "agent": "critic", "text": final})
    return {
        "critique": critique,
        "grounding": grounding.as_dict(),
        "final_answer": final,
        "history": [{"goal": state["goal"], "answer": final}],
    }


def after_critic(state: AgentState) -> str:
    return END if state.get("final_answer") else "synthesizer"


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
NODES = ["planner", *SPECIALISTS, "synthesizer", "critic"]


def build_agentic_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("specialist", specialist_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", dispatch, ["specialist"])
    graph.add_edge("specialist", "synthesizer")
    graph.add_edge("synthesizer", "critic")
    graph.add_conditional_edges("critic", after_critic, ["synthesizer", END])
    return graph.compile(checkpointer=checkpointer)
