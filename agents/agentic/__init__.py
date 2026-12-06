"""Couche agentique de la plateforme BI.

Là où ``agents/multi_agent_graph.py`` exécute un pipeline **figé** (chaque
nœud appelle toujours le même outil), cette couche met en œuvre les patrons
classiques de l'IA agentique :

* **Planification** — un superviseur LLM lit l'objectif de l'utilisateur et
  décide quels agents spécialistes mobiliser, avec quelle consigne
  (``graph.planner_node``).
* **Agents ReAct outillés** — chaque spécialiste raisonne, choisit lui-même
  ses outils MCP (découverts dynamiquement sur le serveur), observe les
  résultats et itère (``react.run_react_agent``).
* **Exécution parallèle** — les spécialistes planifiés tournent en même
  temps (API ``Send`` de LangGraph), en partageant une session MCP.
* **Réflexion / critique** — un critique vérifie que chaque chiffre du
  rapport provient bien d'un résultat d'outil (contrôle déterministe) et
  que la réponse traite l'objectif (contrôle LLM) ; sinon la synthèse est
  révisée (``guardrails.check_grounding``, ``graph.critic_node``).
* **Mémoire** — un checkpointer LangGraph conserve l'historique par espace
  de travail : les questions de suivi tiennent compte des tours précédents.
* **Garde-fous** — budget d'appels d'outils, nombre d'itérations borné,
  SQL en lecture seule, résultats d'outils traités comme des données et
  non comme des instructions (défense contre l'injection de prompt).
* **Traçabilité** — chaque pensée, appel d'outil, observation et décision
  est émis comme événement (flux SSE) et conservé dans la trace finale.
* **Dégradation gracieuse** — sans LLM, les spécialistes exécutent leurs
  outils par défaut et la synthèse est assemblée de façon déterministe.

Point d'entrée : ``agents.agentic.runner.stream_agent_run``.
"""
