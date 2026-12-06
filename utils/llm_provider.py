"""Fournisseur LLM unique pour tous les agents IA de l'application.

Les trois agents qui ont besoin d'un LLM (kpi_analyst_agent, report_agent,
nl_sql_agent) appellent get_llm() plutôt que d'instancier directement un
client Ollama ou Groq. Le fournisseur réel utilisé dépend de la variable
d'environnement LLM_PROVIDER :

- "ollama" (par défaut) : modèle local via Ollama — gratuit, mais nécessite
  qu'Ollama tourne sur la machine (développement local, VPS avec Ollama).
- "groq"   : API cloud Groq (gratuite avec limite de débit) — nécessite
  GROQ_API_KEY, adapté à un hébergement gratuit qui ne peut pas faire
  tourner Ollama (ex. Render free tier).

Ce découplage permet de développer en local avec Ollama et de déployer en
production avec Groq sans toucher au code des agents eux-mêmes.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Any

from utils.config import config

_TOKEN = re.compile(r"\w+|[^\w\s]")


def approximate_token_ids(text: str) -> list[int]:
    """Compteur de tokens local, sans dépendance.

    Sans cette fonction, langchain se rabat sur le tokenizer GPT-2 de la
    bibliothèque « transformers » quand il doit compter des tokens. Si
    transformers est présent dans l'environnement, il charge PyTorch ; une
    installation PyTorch défectueuse (fréquent sous Windows : « WinError
    1114 ... c10.dll ») fait alors échouer chaque appel au modèle, alors que
    l'application n'a jamais eu besoin de PyTorch. Un décompte approximatif
    suffit à langchain.
    """
    return list(range(len(_TOKEN.findall(text))))


def ollama_base_url() -> str:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
    return host if host.startswith("http") else f"http://{host}"


@lru_cache(maxsize=1)
def get_llm():
    """Retourne le client LLM configuré (mis en cache : une seule instance)."""
    if config.llm_provider == "groq":
        return _build_groq_llm()

    if config.llm_provider == "ollama":
        return _build_ollama_llm()

    raise ValueError(
        f"LLM_PROVIDER inconnu : « {config.llm_provider} ». Valeurs acceptées : 'ollama' ou 'groq'."
    )


def _build_ollama_llm():
    from langchain_ollama import OllamaLLM

    return OllamaLLM(
        model=config.ollama_model,
        base_url=ollama_base_url(),
        custom_get_token_ids=approximate_token_ids,
        # Échoue clairement en cas de souci plutôt que de bloquer indéfiniment
        # si Ollama ne répond pas (processus non démarré, modèle non chargé...).
        timeout=60,
    )


def _build_groq_llm():
    if not config.groq_api_key:
        raise ValueError(
            "LLM_PROVIDER=groq mais GROQ_API_KEY n'est pas défini. "
            "Créez une clé gratuite sur https://console.groq.com/keys "
            "et renseignez-la dans votre fichier .env."
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=config.groq_model,
        custom_get_token_ids=approximate_token_ids,
        api_key=config.groq_api_key,
        temperature=0.3,
        # Sans ces limites, un souci réseau ou une limite de débit peut faire
        # patienter l'utilisateur plusieurs minutes sans aucun retour avant
        # l'échec final. On préfère échouer vite avec un message clair.
        timeout=45,
        max_retries=1,
    )


@lru_cache(maxsize=1)
def get_chat_model():
    """Modèle de *chat* capable d'appeler des outils (function calling).

    Utilisé par la couche agentique (agents/agentic) : les agents ReAct
    reçoivent les outils MCP via ``bind_tools`` et décident eux-mêmes
    lesquels appeler. ``get_llm`` (complétion de texte) reste utilisé par
    les agents rédactionnels historiques.
    """
    if config.llm_provider == "groq":
        return _build_groq_llm()
    if config.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.ollama_model,
            base_url=ollama_base_url(),
            custom_get_token_ids=approximate_token_ids,
            temperature=0.1,
            # Ollama traite par défaut les requêtes une à une (OLLAMA_NUM_PARALLEL) :
            # les spécialistes parallèles font la queue, d'où une marge large.
            client_kwargs={"timeout": float(os.getenv("OLLAMA_TIMEOUT", "240"))},
        )
    raise ValueError(
        f"LLM_PROVIDER inconnu : « {config.llm_provider} ». Valeurs acceptées : 'ollama' ou 'groq'."
    )


def explain_llm_error(exception: Exception) -> str:
    """Message d'erreur LLM actionnable (version publique de ``_explain``)."""
    return _explain(exception)


class LLMUnavailableError(RuntimeError):
    """Le fournisseur LLM configuré est injoignable ou mal configuré."""


def describe_provider() -> dict[str, str]:
    """Fournisseur et modèle actifs, pour l'affichage (sans secret)."""
    if config.llm_provider == "groq":
        return {"provider": "groq", "model": config.groq_model}
    return {"provider": config.llm_provider, "model": config.ollama_model}


_STATUS_TTL_S = 15.0
_status_cache: dict[str, Any] = {"at": 0.0, "value": None}


def check_llm(timeout: float = 1.5) -> dict[str, Any]:
    """Le modèle est-il réellement joignable ? (résultat mis en cache 15 s)

    Ollama : interroge /api/tags et vérifie que le modèle est téléchargé.
    Groq : vérifie seulement la présence de la clé (aucun appel facturé).
    """
    now = time.monotonic()
    if _status_cache["value"] is not None and now - _status_cache["at"] < _STATUS_TTL_S:
        return _status_cache["value"]

    status = {**describe_provider(), "ready": False, "detail": ""}
    if config.llm_provider == "groq":
        status["ready"] = bool(config.groq_api_key)
        status["detail"] = "Clé configurée." if status["ready"] else "GROQ_API_KEY manquante dans .env."
    elif config.llm_provider == "ollama":
        try:
            with urllib.request.urlopen(f"{ollama_base_url()}/api/tags", timeout=timeout) as response:
                models = {m.get("name", "") for m in json.load(response).get("models", [])}
            wanted = config.ollama_model
            present = wanted in models or f"{wanted}:latest" in models
            status["ready"] = present
            status["detail"] = (
                "Modèle prêt." if present else f"Modèle absent : exécutez « ollama pull {wanted} »."
            )
        except (urllib.error.URLError, OSError, ValueError):
            status["detail"] = "Ollama ne répond pas : lancez « ollama serve »."
    else:
        status["detail"] = f"LLM_PROVIDER inconnu : {config.llm_provider}."

    _status_cache.update(at=now, value=status)
    return status


def _explain(exception: Exception) -> str:
    text = str(exception)
    lowered = text.lower()
    if "winerror 1114" in lowered or ".dll" in lowered or "torch" in lowered:
        return (
            "Une bibliothèque native de l'environnement Python (PyTorch) n'a pas pu se charger. "
            "Utilisez un environnement dédié au projet : python -m venv .venv, puis "
            "pip install -r requirements.txt."
        )
    if config.llm_provider == "ollama" and (
        "connection refused" in lowered or "failed to connect" in lowered or "connecterror" in lowered
    ):
        return (
            "Ollama ne répond pas. Lancez « ollama serve » puis "
            f"« ollama pull {config.ollama_model} », ou passez LLM_PROVIDER=groq dans .env."
        )
    if "not found" in lowered and config.llm_provider == "ollama":
        return f"Modèle Ollama absent. Exécutez « ollama pull {config.ollama_model} »."
    if "401" in lowered or "invalid api key" in lowered:
        return "Clé GROQ_API_KEY refusée. Vérifiez-la sur https://console.groq.com/keys."
    if "rate limit" in lowered or "429" in lowered:
        return "Limite de débit Groq atteinte. Réessayez dans une minute."
    if "timed out" in lowered or "timeout" in lowered:
        return f"Le modèle {describe_provider()['model']} n'a pas répondu à temps."
    return text


def invoke_llm(prompt: str) -> str:
    """Invoque le LLM configuré et retourne toujours une chaîne de caractères.

    OllamaLLM.invoke() renvoie directement une str, alors que ChatGroq.invoke()
    (un modèle de chat) renvoie un objet AIMessage dont le texte est dans
    .content. Ce helper masque cette différence aux agents appelants.

    Les erreurs réseau/configuration sont traduites en LLMUnavailableError
    avec une consigne de correction explicite.
    """
    try:
        response = get_llm().invoke(prompt)
    except ValueError:
        raise
    except Exception as exception:  # noqa: BLE001
        raise LLMUnavailableError(_explain(exception)) from exception
    return response.content if hasattr(response, "content") else str(response)
