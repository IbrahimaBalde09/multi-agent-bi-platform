"""Point d'entrée de l'application (``gunicorn app_flask:app``).

L'assemblage se trouve dans ``web.create_app`` ; ce module expose simplement
l'instance pour le serveur WSGI et le lancement local.
"""

from __future__ import annotations

from utils.config import config
from web import create_app

app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=config.port, debug=config.debug, threaded=True)
