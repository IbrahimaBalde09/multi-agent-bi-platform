"""Tests de utils.llm_provider : bascule Ollama (local) <-> Groq (cloud).

Ne fait aucun appel réseau réel (pas de clé API valide dans l'environnement
de test) : vérifie uniquement la logique de sélection et d'instanciation.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_llm_cache(monkeypatch):
    """get_llm() est mis en cache (lru_cache) : on le réinitialise entre
    chaque test pour que les variables d'environnement modifiées prennent
    effet, et on recharge utils.config pour la même raison."""
    import importlib

    import utils.config
    import utils.llm_provider

    yield

    if hasattr(utils.llm_provider.get_llm, "cache_clear"):
        utils.llm_provider.get_llm.cache_clear()
    importlib.reload(utils.config)
    importlib.reload(utils.llm_provider)


def test_default_provider_is_ollama(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    import importlib

    import utils.config
    import utils.llm_provider

    importlib.reload(utils.config)
    importlib.reload(utils.llm_provider)

    llm = utils.llm_provider.get_llm()
    assert type(llm).__name__ == "OllamaLLM"


def test_groq_provider_without_api_key_raises_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    import importlib

    import utils.config
    import utils.llm_provider

    importlib.reload(utils.config)
    importlib.reload(utils.llm_provider)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        utils.llm_provider.get_llm()


def test_groq_provider_with_api_key_instantiates_chatgroq(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")
    import importlib

    import utils.config
    import utils.llm_provider

    importlib.reload(utils.config)
    importlib.reload(utils.llm_provider)

    llm = utils.llm_provider.get_llm()
    assert type(llm).__name__ == "ChatGroq"


def test_unknown_provider_raises_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai-legacy-typo")
    import importlib

    import utils.config
    import utils.llm_provider

    importlib.reload(utils.config)
    importlib.reload(utils.llm_provider)

    with pytest.raises(ValueError, match="LLM_PROVIDER inconnu"):
        utils.llm_provider.get_llm()


def test_invoke_llm_normalizes_chat_message_response(monkeypatch):
    """ChatGroq.invoke() renvoie un objet avec .content ; OllamaLLM.invoke()
    renvoie directement une str. invoke_llm() doit toujours renvoyer une str."""
    import utils.llm_provider

    class FakeMessage:
        content = "réponse du modèle"

    class FakeChatLLM:
        def invoke(self, prompt):
            return FakeMessage()

    class FakeStringLLM:
        def invoke(self, prompt):
            return "réponse directe"

    monkeypatch.setattr(utils.llm_provider, "get_llm", lambda: FakeChatLLM())
    assert utils.llm_provider.invoke_llm("test") == "réponse du modèle"

    monkeypatch.setattr(utils.llm_provider, "get_llm", lambda: FakeStringLLM())
    assert utils.llm_provider.invoke_llm("test") == "réponse directe"
