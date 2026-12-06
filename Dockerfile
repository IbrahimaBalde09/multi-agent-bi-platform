# syntax=docker/dockerfile:1.7

# ---- Étape 1 : dépendances, compilées dans un environnement isolé --------
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- Étape 2 : image d'exécution minimale, utilisateur non root --------
FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app . .
RUN mkdir -p uploads cleaned_data dataset_databases reports instance/workspaces \
    && chown -R app:app uploads cleaned_data dataset_databases reports instance
USER app

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"5000\")}/api/health')" || exit 1

# gthread : le flux SSE du pipeline occupe un thread, pas un worker entier.
CMD gunicorn app_flask:app --bind 0.0.0.0:${PORT} --worker-class gthread --workers 2 --threads 8 --timeout 180
