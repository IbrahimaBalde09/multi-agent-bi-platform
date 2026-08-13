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

from functools import lru_cache

from utils.config import config


@lru_cache(maxsize=1)
def get_llm():
    """Retourne le client LLM configuré (mis en cache : une seule instance)."""
    if config.llm_provider == "groq":
        return _build_groq_llm()

    if config.llm_provider == "ollama":
        return _build_ollama_llm()

    raise ValueError(
        f"LLM_PROVIDER inconnu : « {config.llm_provider} ». "
        "Valeurs acceptées : 'ollama' ou 'groq'."
    )


def _build_ollama_llm():
    from langchain_ollama import OllamaLLM

    return OllamaLLM(
        model=config.ollama_model,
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
        api_key=config.groq_api_key,
        temperature=0.3,
        # Sans ces limites, un souci réseau ou une limite de débit peut faire
        # patienter l'utilisateur plusieurs minutes sans aucun retour avant
        # l'échec final. On préfère échouer vite avec un message clair.
        timeout=45,
        max_retries=1,
    )


def invoke_llm(prompt: str) -> str:
    """Invoque le LLM configuré et retourne toujours une chaîne de caractères.

    OllamaLLM.invoke() renvoie directement une str, alors que ChatGroq.invoke()
    (un modèle de chat) renvoie un objet AIMessage dont le texte est dans
    .content. Ce helper masque cette différence aux agents appelants, qui
    peuvent rester inchangés quel que soit le fournisseur actif.
    """
    response = get_llm().invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)
