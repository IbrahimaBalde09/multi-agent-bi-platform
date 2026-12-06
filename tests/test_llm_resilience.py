"""Régression : « WinError 1114 ... torch\\lib\\c10.dll » à chaque appel au LLM.

langchain compte les tokens avec le tokenizer GPT-2 de « transformers »
quand le modèle n'a pas de méthode dédiée. Dans un environnement partagé où
transformers est installé avec un PyTorch défectueux, cet import échouait
et faisait tomber l'assistant SQL, l'analyste KPI et la synthèse, alors que
l'application n'utilise pas PyTorch.
"""

from __future__ import annotations

import sys
import types

import pytest

from utils import llm_provider


@pytest.fixture
def broken_transformers(monkeypatch):
    """Simule un transformers dont l'import charge un PyTorch cassé."""
    module = types.ModuleType("transformers")

    def __getattr__(name):
        raise OSError('[WinError 1114] Error loading "torch\\\\lib\\\\c10.dll" or one of its dependencies.')

    module.__getattr__ = __getattr__
    monkeypatch.setitem(sys.modules, "transformers", module)
    from langchain_core.language_models import base

    base._get_tokenizer_module.cache_clear()
    base.get_tokenizer.cache_clear()
    yield
    base._get_tokenizer_module.cache_clear()
    base.get_tokenizer.cache_clear()


def test_default_langchain_path_would_crash(broken_transformers):
    from langchain_ollama import OllamaLLM

    with pytest.raises(OSError, match="1114"):
        OllamaLLM(model="qwen2.5:3b").get_num_tokens("bonjour")


def test_configured_llm_never_touches_transformers(broken_transformers):
    llm_provider.get_llm.cache_clear()
    try:
        assert llm_provider.get_llm().get_num_tokens("Quel est l'âge moyen des fumeurs ?") == 9
    finally:
        llm_provider.get_llm.cache_clear()


def test_dll_errors_get_an_actionable_message(monkeypatch):
    class Broken:
        def invoke(self, _prompt):
            raise OSError("[WinError 1114] Error loading c10.dll")

    monkeypatch.setattr(llm_provider, "get_llm", lambda: Broken())
    with pytest.raises(llm_provider.LLMUnavailableError, match="environnement dédié"):
        llm_provider.invoke_llm("bonjour")


def test_check_llm_reports_unreachable_ollama(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    llm_provider._status_cache.update(at=0.0, value=None)
    status = llm_provider.check_llm(timeout=0.5)
    llm_provider._status_cache.update(at=0.0, value=None)
    assert status["ready"] is False
    assert "ollama serve" in status["detail"]


def test_guard_turns_broken_transformers_into_clean_import_error(tmp_path):
    """Reproduit langchain-core < 1.6, qui fait au chargement :
        try: from transformers import ...  except ImportError: ...
    Un transformers dont l'import lève OSError (PyTorch cassé) faisait tout
    tomber. Avec la protection, l'import échoue proprement en ImportError."""
    import subprocess
    import textwrap
    from pathlib import Path

    fake = tmp_path / "transformers"
    fake.mkdir()
    (fake / "__init__.py").write_text('raise OSError("[WinError 1114] torch\\\\lib\\\\c10.dll")\n')
    script = textwrap.dedent(
        """
        import utils  # applique utils.runtime_guards
        try:
            from transformers import GPT2TokenizerFast
        except ImportError:
            print("ImportError propre")
        """
    )
    project = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project,
        env={"PYTHONPATH": f"{tmp_path}{__import__('os').pathsep}{project}", "PATH": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.stdout.strip() == "ImportError propre", result.stderr
