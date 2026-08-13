# Plateforme Multi-Agents de Business Intelligence

Plateforme web (Flask) d'analyse de données assistee par une architecture
**multi-agents reellement basee sur le Model Context Protocol (MCP)** :
importez un dataset CSV/Excel, nettoyez-le, interrogez-le en langage
naturel, et lancez un pipeline de 5 agents IA orchestres par LangGraph qui
consomment les capacites d'analyse via de vrais outils MCP.

## Sommaire

- [Fonctionnalites](#fonctionnalites)
- [Architecture](#architecture)
- [Pourquoi MCP ici, concretement](#pourquoi-mcp-ici-concretement)
- [Prerequis](#prerequis)
- [Installation](#installation)
- [Lancer l'application](#lancer-lapplication)
- [Tests](#tests)
- [Docker](#docker)
- [Structure du projet](#structure-du-projet)
- [Limites connues](#limites-connues)

## Fonctionnalites

- **Import de dataset** CSV / XLSX / XLS (50 Mo max), profilage qualite automatique
- **Nettoyage intelligent** : normalisation des colonnes, doublons, valeurs manquantes, dates, outliers
- **KPI dynamiques** : detection automatique des colonnes numeriques, categorielles et temporelles, sans schema predefini
- **SQL Agent (IA)** : questions en langage naturel traduites en SQL par un LLM local (Ollama, `qwen2.5:3b`), validees avant execution
- **Editeur SQL manuel**, en lecture seule
- **Detection d'anomalies** (Isolation Forest) et **prevision** (regression lineaire) generiques, applicables a n'importe quel dataset
- **Pipeline Multi-Agents (MCP)** : 5 agents orchestres par LangGraph, consommant un vrai serveur MCP
- **Rapport IA** exportable en PDF
- **Graphiques automatiques** (Chart.js)

## Architecture

```
                     +---------------------------+
   Navigateur  --->  |   app_flask.py (Flask)    |
                     |  upload / nettoyage /     |
                     |  SQL / KPI / dashboard    |
                     +-------------+-------------+
                                   |
                                   | declenche
                                   v
                     +---------------------------+
                     |  agents/orchestrator.py   |  <-- point d'entree unique
                     +-------------+-------------+
                                   |
                                   v
                +----------------------------------+
                |  agents/multi_agent_graph.py      |
                |  (LangGraph -- orchestration)     |
                |                                    |
                |  kpi_agent --> kpi_analyst_agent   |  (LLM local)
                |      |                              |
                |      v                              |
                |  anomaly_agent --> forecast_agent   |
                |      |                              |
                |      v                              |
                |  report_agent                       |  (LLM local)
                +----------------+-------------------+
                                 |  appels d'outils via
                                 |  protocole MCP (stdio)
                                 v
                +----------------------------------+
                |   mcp_server/client.py            |
                |   (session MCP ClientSession)      |
                +----------------+-------------------+
                                 |
                                 v
                +----------------------------------+
                |   mcp_server/server.py            |
                |   (FastMCP -- sous-processus)      |
                |                                    |
                |  - profile_active_dataset          |
                |  - get_kpis                        |
                |  - detect_dataset_anomalies         |
                |  - forecast_dataset_metric          |
                |  - run_readonly_sql                |
                |  - validate_sql                     |
                +----------------+-------------------+
                                 |
                                 v
                     Base SQLite du dataset actif
                     (services/dataset_service.py)
```

## Pourquoi MCP ici, concretement

Beaucoup de projets "multi-agents" appellent en realite des fonctions
Python directement les unes apres les autres. Ici, les agents de donnees
du pipeline (`kpi_agent`, `anomaly_agent`, `forecast_agent`) n'importent
**aucune** logique metier directement : ils passent systematiquement par
`mcp_server/client.py`, qui ouvre une vraie session MCP (protocole JSON-RPC
sur stdio, SDK officiel `mcp`) vers `mcp_server/server.py`, lance comme
sous-processus independant.

Concretement, cela signifie que :

- `mcp_server/server.py` peut etre utilise par **n'importe quel client MCP**
  (Claude Desktop, un autre agent, l'inspecteur MCP officiel `mcp dev`),
  pas seulement par cette application Flask
- les agents de raisonnement (LLM) et les outils de donnees sont
  **decouples** : changer l'implementation d'un outil ne touche pas au
  pipeline d'orchestration
- l'inventaire des capacites est **decouvrable** dynamiquement
  (`ClientSession.list_tools()`), ce qui est verifie par
  `tests/test_mcp_server.py`

## Prerequis

- Python 3.12+
- [Ollama](https://ollama.com) installe et lance en local, avec le modele utilise :
  ```bash
  ollama pull qwen2.5:3b
  ollama serve
  ```
  Sans Ollama, l'application fonctionne quand meme : les etapes non-LLM
  (KPI, anomalies, prevision, SQL) restent pleinement fonctionnelles ; seules
  les etapes de redaction IA (`kpi_analyst_agent`, `report_agent`,
  `nl_sql_agent`) echouent proprement avec un message d'erreur explicite.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate

pip install -r requirements.txt
# Pour lancer les tests egalement :
pip install -r requirements-dev.txt

cp .env.example .env
# Puis editez .env : generez une vraie valeur pour FLASK_SECRET_KEY :
python -c "import secrets; print(secrets.token_hex(32))"
```

## Lancer l'application

```bash
python app_flask.py
```

Puis ouvrez [http://localhost:5000](http://localhost:5000).

Pour explorer le serveur MCP independamment de l'application web (utile en
demonstration ou en debogage) :

```bash
mcp dev mcp_server/server.py
```

## Tests

```bash
pytest                      # suite complete (35 tests)
pytest -m "not integration" # tests unitaires uniquement, sans sous-processus MCP
pytest --cov=agents --cov=mcp_server --cov=services  # avec couverture
```

La suite couvre notamment :
- la securite du SQL Agent (`test_query_validator.py`) : requetes en ecriture rejetees, colonnes inexistantes detectees malgre le piege des guillemets doubles de SQLite
- la detection generique de colonnes (`test_kpi_agent.py`), avec un test de non-regression sur un bug corrige pendant ce travail (une date ou une metrique numerique quasi-unique etait classee a tort comme identifiant)
- le pipeline MCP de bout en bout, via une vraie session client-serveur (`test_mcp_server.py`)
- l'application Flask complete, upload et pipeline multi-agents inclus (`test_app_flask.py`)

## Docker

```bash
docker compose up --build
```

Ollama doit tourner sur la machine hote (voir Prerequis) ; le conteneur y
accede via `host.docker.internal`. L'ancienne configuration avec PostgreSQL
est conservee dans `legacy/docker-compose.postgres.yml`.

## Fournisseur LLM : Ollama (local) ou Groq (cloud)

Les 3 agents qui utilisent un LLM (`kpi_analyst_agent`, `report_agent`,
`nl_sql_agent`) passent tous par `utils/llm_provider.py`, qui choisit le
fournisseur selon `LLM_PROVIDER` dans `.env` :

- `LLM_PROVIDER=ollama` (par défaut) : modèle local, gratuit, nécessite
  Ollama lancé sur la machine — adapté au développement.
- `LLM_PROVIDER=groq` : API cloud [Groq](https://console.groq.com/keys)
  (gratuite avec limite de débit), aucune installation locale requise —
  nécessaire pour déployer sur un hébergeur qui ne peut pas faire tourner
  Ollama (ex. Render free tier). Nécessite `GROQ_API_KEY`.

## Déploiement (Render, gratuit)

1. Créez une clé API gratuite sur [console.groq.com/keys](https://console.groq.com/keys)
2. Poussez le projet sur GitHub (voir plus haut)
3. Sur [render.com](https://render.com), New → Blueprint, sélectionnez le
   dépôt : `render.yaml` configure tout automatiquement (build, démarrage
   via `gunicorn`, `LLM_PROVIDER=groq`)
4. Render vous demandera la valeur de `GROQ_API_KEY` (marquée `sync: false`
   dans `render.yaml`, donc jamais commitée) : collez votre clé
5. Déployez — l'app est accessible sur `https://<nom-du-service>.onrender.com`

**Limite connue du plan gratuit Render** : le système de fichiers est
éphémère (les bases SQLite des datasets importés sont perdues à chaque
redéploiement ou veille prolongée du service). Adapté à une démonstration
portfolio ; pour un usage persistant, passez sur un plan payant avec disque
attaché, ou un VPS (voir ci-dessous).

**Alternative VPS (Hetzner, DigitalOcean...)** : avec un vrai VPS, Ollama
peut tourner directement dessus (`LLM_PROVIDER=ollama`, pas de coût API) et
le système de fichiers est persistant. Utilisez alors `docker compose up -d
--build` directement sur le VPS.

## Structure du projet

```
app_flask.py              Application Flask principale
agents/                   Agents metier (KPI, nettoyage, SQL, anomalies, prevision...)
mcp_server/                Serveur MCP (server.py) et client MCP (client.py)
services/                 Services partages (gestion des bases SQLite par dataset)
utils/                    Configuration centralisee (utils/config.py)
templates/, static/       Interface web (dashboard.html, dashboard.css)
tests/                    Suite pytest (35 tests, unitaires + integration)
legacy/                   Anciens prototypes conserves pour reference (non utilises
                           par l'application actuelle) : premier prototype Streamlit,
                           ebauches MCP non fonctionnelles, scripts PostgreSQL
```

## Limites connues

- Le pipeline multi-agents redemarre un sous-processus MCP a chaque appel
  d'outil (session stateless) : simple et robuste, mais pas optimise pour
  un usage a tres haute frequence. Un pooling de connexions serait la
  prochaine etape logique en production.
- La detection d'anomalies et de tendance necessite respectivement au moins
  2 colonnes numeriques / 10 lignes, et une colonne de date + 3 periodes
  mensuelles : sur des datasets tres pauvres, ces agents renvoient une
  raison explicite plutot qu'un resultat.
- Les fonctionnalites liees a Ollama necessitent une instance locale : il
  n'y a pas de repli automatique vers une API cloud.
