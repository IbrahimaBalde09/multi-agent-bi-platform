"""Application web (Flask) de la plateforme BI multi-agents.

``create_app`` assemble l'application : configuration, sécurité, pages HTML
(``web.pages``) et API JSON / Server-Sent Events (``web.api``).
"""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

from flask import Flask

import utils.runtime_guards  # noqa: F401  (avant tout import de langchain)
from utils.config import BASE_DIR, config


def create_app(overrides: dict[str, Any] | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config.update(
        SECRET_KEY=config.secret_key,
        MAX_CONTENT_LENGTH=config.max_content_length,
        PERMANENT_SESSION_LIFETIME=timedelta(days=7),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=config.secure_cookies,
        CSRF_ENABLED=True,
        UPLOAD_DIR=BASE_DIR / "uploads",
        CLEANED_DATA_DIR=BASE_DIR / "cleaned_data",
        DATASETS_DIR=BASE_DIR / "dataset_databases",
        WORKSPACE_DIR=BASE_DIR / "instance" / "workspaces",
    )
    if overrides:
        app.config.update(overrides)

    for key in ("UPLOAD_DIR", "CLEANED_DATA_DIR", "DATASETS_DIR", "WORKSPACE_DIR"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.DEBUG if config.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    from web.api import api
    from web.filters import init_filters
    from web.pages import pages
    from web.security import init_security

    init_security(app)
    init_filters(app)
    app.register_blueprint(pages)
    app.register_blueprint(api)
    return app
