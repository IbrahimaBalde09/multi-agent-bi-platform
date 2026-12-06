"""État de travail de l'utilisateur, stocké côté serveur.

Auparavant, tout l'état (métadonnées du dataset, mapping des colonnes,
historique de l'assistant SQL, rapport IA en cache) vivait dans le cookie
de session Flask. Un cookie est plafonné à ~4 Ko : un rapport IA de quelques
paragraphes, ou un dataset d'une cinquantaine de colonnes, suffisait à le
dépasser. Le navigateur rejette alors le cookie et l'utilisateur « perd »
silencieusement son dataset.

Désormais, le cookie ne contient qu'un identifiant opaque d'espace de
travail ; l'état complet est un fichier JSON côté serveur, écrit de façon
atomique (fichier temporaire + ``os.replace``).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from flask import current_app, session

_SESSION_KEY = "workspace_id"
_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_lock = threading.RLock()


def _workspace_dir() -> Path:
    directory = Path(current_app.config["WORKSPACE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def workspace_id() -> str:
    """Identifiant de l'espace de travail courant (créé au premier accès)."""
    value = session.get(_SESSION_KEY)
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        value = uuid.uuid4().hex
        session[_SESSION_KEY] = value
        session.permanent = True
    return value


def _path() -> Path:
    return _workspace_dir() / f"{workspace_id()}.json"


def load() -> dict[str, Any]:
    path = _path()
    with _lock:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return data if isinstance(data, dict) else {}


def save(data: dict[str, Any]) -> None:
    path = _path()
    with _lock:
        handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".ws-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, default=str)
            os.replace(temp_name, path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise


def get(key: str, default: Any = None) -> Any:
    return load().get(key, default)


def update(**changes: Any) -> dict[str, Any]:
    """Applique des changements ; une valeur ``None`` supprime la clé."""
    with _lock:
        data = load()
        for key, value in changes.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        save(data)
        return data


def clear() -> None:
    with _lock:
        _path().unlink(missing_ok=True)
