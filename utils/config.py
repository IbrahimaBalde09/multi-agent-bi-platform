"""Configuration centralisée de l'application.

Toutes les valeurs configurables (secrets, ports, fournisseur LLM...) passent
par ce module plutôt que par des appels os.getenv() dispersés dans le code
(comme c'était le cas auparavant dans app_flask.py et utils/db_connection.py).

En production, FLASK_SECRET_KEY doit impérativement être défini via une
variable d'environnement : la valeur par défaut ci-dessous n'est acceptable
qu'en développement local et déclenche un avertissement explicite sinon.
"""

from __future__ import annotations

import os
import secrets
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

_DEV_ONLY_SECRET_KEY = "change-me-in-production"


def _resolve_secret_key() -> str:
    configured = os.getenv("FLASK_SECRET_KEY", "").strip()

    if configured and configured != _DEV_ONLY_SECRET_KEY:
        return configured

    if os.getenv("FLASK_DEBUG", "0") == "1":
        # Développement local : une clé aléatoire à chaque démarrage suffit
        # (elle invalide juste les sessions existantes à chaque redémarrage).
        return secrets.token_hex(32)

    warnings.warn(
        "FLASK_SECRET_KEY n'est pas configuré (ou utilise encore la valeur "
        "par défaut de développement). Définissez une vraie valeur secrète "
        "dans .env avant tout déploiement en production.",
        RuntimeWarning,
        stacklevel=2,
    )
    return secrets.token_hex(32)


@dataclass(frozen=True)
class AppConfig:
    secret_key: str = field(default_factory=_resolve_secret_key)
    port: int = int(os.getenv("PORT", "5000"))
    debug: bool = os.getenv("FLASK_DEBUG", "0") == "1"
    max_content_length: int = 50 * 1024 * 1024  # 50 Mo
    # Cookies « Secure » (envoyés en HTTPS uniquement). Désactivé par défaut
    # pour le développement local en HTTP ; activé dans render.yaml.
    secure_cookies: bool = os.getenv("SECURE_COOKIES", "0") == "1"

    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


config = AppConfig()
