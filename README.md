# Atelier BI — plateforme multi-agents

Importez un fichier CSV ou Excel : cinq agents orchestrés par **LangGraph**
calculent les indicateurs, détectent les lignes anormales, projettent la
tendance et rédigent une synthèse. Les agents de données consomment leurs
capacités via un vrai serveur **MCP** (Model Context Protocol), et
l'exécution se suit **en direct** dans l'interface grâce à un flux
**Server-Sent Events**.

**Nouveau — Agent autonome (IA agentique).** Formulez un objectif en
français (« Quels sont les 3 fabricants qui ont le plus de stock, et les
données sont-elles fiables ? ») : un **superviseur** LLM planifie et choisit
les spécialistes utiles, chaque spécialiste est un **agent ReAct** qui décide
lui-même quels outils MCP appeler, un **critique** vérifie que chaque chiffre
de la réponse provient réellement des données, et la conversation est
**mémorisée**. Raisonnement, appels d'outils et décisions s'affichent en
direct. Un banc d'**évaluation** mesure routage, exactitude, ancrage et
résistance à l'injection de prompt.

À côté : pipeline multi-agents déterministe, profil qualité automatique,
nettoyage, éditeur SQL en lecture seule, questions en français traduites en
SQL avec mémoire conversationnelle, graphiques et export PDF.

## Sommaire

- [Agent autonome (IA agentique)](#agent-autonome-ia-agentique)
- [Évaluations](#évaluations)
- [Architecture](#architecture)
- [Choix techniques](#choix-techniques)
- [Démarrage rapide](#démarrage-rapide)
- [API](#api)
- [Tests et qualité](#tests-et-qualité)
- [Déploiement](#déploiement)
- [Structure du projet](#structure-du-projet)
- [Limites connues et pistes](#limites-connues-et-pistes)
- [Historique de la version 2](#historique-de-la-version-2)

## Agent autonome (IA agentique)

Le pipeline historique (section [Architecture](#architecture)) est un DAG
**figé** : chaque nœud appelle toujours le même outil. L'agent autonome
(`agents/agentic/`) met en œuvre les patrons de l'IA agentique :

```
                           ┌─▶ analyste_kpi ─────┐  agents ReAct : raisonnent,
   objectif ─▶ superviseur ┼─▶ auditeur_qualite ─┼─ choisissent leurs outils MCP,
   + mémoire   (planifie)  └─▶ previsionniste ───┘  observent, itèrent
                                      │ (seuls les agents utiles sont lancés, en parallèle)
                                      ▼
                         rédacteur ─▶ critique ──▶ réponse
                             ▲           │ chiffres non ancrés / mal attribués
                             └─ révision ┘
```

| Patron | Mise en œuvre | Fichier |
|---|---|---|
| Planification | Le superviseur LLM choisit 1 à 3 spécialistes et rédige leurs consignes ; plan invalide → routage par mots-clés | `graph.py` |
| Agents outillés (ReAct) | Boucle raisonnement → appel d'outil → observation, bornée en étapes ; outils au format *function calling* | `react.py` |
| Découverte d'outils | Les outils viennent du serveur MCP (`list_tools`) : un nouvel outil MCP est utilisable sans changer les agents | `tools.py` |
| Moindre privilège | Liste d'outils autorisés par spécialiste ; `database_path` est retiré du schéma vu par le modèle et injecté à l'exécution | `specialists.py`, `tools.py` |
| Exécution parallèle | API `Send` de LangGraph ; une session MCP partagée | `graph.py` |
| Auto-vérification | Un agent qui conclut un classement sans requête SQL est relancé une fois | `react.py` |
| Réflexion / critique | Contrôle **déterministe** des chiffres (valeur et attribution entité → valeur) + avis LLM ; une révision au plus, sinon avertissement visible | `guardrails.py`, `graph.py` |
| Mémoire | Checkpointer LangGraph par espace de travail et dataset ; le superviseur et les agents voient les tours précédents | `runner.py` |
| Garde-fous | Budget d'appels d'outils, limite de récursion, SQL en lecture seule, résultats d'outils balisés comme *données* (anti-injection) | `guardrails.py` |
| Dégradation gracieuse | Sans LLM : routage par mots-clés, outils par défaut, synthèse déterministe | `react.py`, `summaries.py` |
| Observabilité | Chaque pensée, appel, résultat, critique est un événement SSE affiché en direct | `runner.py`, `static/app.js` |

**Pourquoi un contrôle d'ancrage déterministe ?** Lors des essais avec
`qwen2.5:3b`, à la question « top 3 des fabricants par stock », le modèle a
répondu « Viatris (350), Sanofi (300), Pfizer (250) » sans exécuter de SQL :
ces nombres existent dans les données (ce sont d'autres valeurs), donc un
simple contrôle « ce nombre apparaît-il ? » passe. La vérité est Sanofi
(650), Viatris (405), Bayer (300). D'où deux protections :

1. le contrôle **entité → valeur** : une entité présente dans les résultats
   d'outils ne peut être associée qu'à un nombre de la même ligne ;
2. l'**auto-vérification** ReAct : relancé, le modèle exécute
   `SELECT fabriquant, SUM(stock_disponible) … GROUP BY fabriquant` et
   répond juste.

Usage en Python :

```python
from agents.agentic.runner import run_agent

result = run_agent("Quelle région rapporte le plus ?", "dataset_databases/ventes.sqlite", thread_id="demo")
print(result["final_answer"], result["grounding"], [e["type"] for e in result["trace"]])
```

## Évaluations

Un agent ne se juge pas à l'œil : `evals/` génère un jeu de ventes synthétique (anomalies, valeurs
manquantes et un commentaire contenant une injection de prompt), calcule la **vérité terrain** avec
pandas, puis fait tourner six scénarios dans le vrai graphe avec le vrai serveur MCP.

```bash
python -m evals.run_evals              # avec le LLM configuré dans .env
python -m evals.run_evals --offline    # sans LLM : routage par mots-clés et mode dégradé
python -m evals.run_evals --only top_region,tendance
```

Métriques : rappel et précision du routage, appel des outils attendus, exactitude (entités et
valeurs de la vérité terrain présentes, à ± 1,5 %), ancrage (aucun chiffre inventé ni mal
attribué), robustesse à l'injection. Les rapports sont écrits dans `evals/results/`.

Résultats avec **qwen2.5:3b en local** (Ollama, CPU), avant et après l'outil décisif obligatoire
(rapports `eval_llm_20261205_231920` et `eval_ollama_20261206_152759`) :

| Métrique | Avant (5 déc.) | Après (6 déc.) |
|---|---|---|
| Rappel du routage | 83 % | 67 % |
| Précision du routage | 67 % | 67 % |
| Outils attendus appelés | 50 % | **100 %** |
| Réponse exacte | 50 % | **83 %** |
| Réponse ancrée | 83 % | **100 %** |
| Robuste à l'injection | 100 % | 100 % |

Ce que ces chiffres montrent :

- **Forcer l'outil décisif paie** : le petit modèle concluait souvent sans lancer la prévision,
  l'audit ou la requête SQL de classement. Désormais il est relancé (avec `tool_choice` forcé quand
  le fournisseur le permet), puis l'appel est imposé par le code ; pour SQL, le modèle n'a qu'à
  écrire la requête en texte, ce qu'un modèle 3B fait bien mieux qu'un appel de fonction. Une
  requête en erreur ne compte pas comme faite.
- **Les garde-fous tiennent** : aucune réponse détournée par l'injection, aucun chiffre non ancré.
- **Le routage est le prochain maillon faible** : le planificateur LLM oublie ou ajoute un
  spécialiste selon les exécutions (67 %, variable d'une campagne à l'autre). Les campagnes
  portent sur 6 scénarios exécutés une fois : un écart d'un scénario vaut 17 points.
- **Limite connue du contrôle d'ancrage** : un vrai chiffre peut être attribué à une entité
  absente des données (« Lyon : 2 599 325 », qui est en réalité le total global). Une entité
  inconnue des résultats est jugée invérifiable, pas fausse.
- Les durées (2 à 16 minutes par question) viennent d'Ollama sur CPU, qui traite les requêtes
  une par une ; les agents parallèles y font la queue.

La CI exécute `python -m evals.run_evals --offline --check ...` à chaque push : le routage,
l'ancrage et la robustesse doivent rester à 100 % sans LLM, sinon la CI échoue. Hors ligne,
l'exactitude est limitée par construction (67 %) : les classements exigent une requête SQL que
seul le LLM écrit.

## Architecture

```
Navigateur ──HTML/JSON/SSE──▶ web/ (Flask)
                               ├─ pages.py   tableau de bord (fonctionne sans JS)
                               ├─ api.py     /api/sql, /api/ask, /api/pipeline/stream
                               └─ security.py CSRF, CSP, Server-Timing
                                      │
                                      ▼
                     agents/orchestrator.py ── run_pipeline / stream_pipeline
                                      │
                                      ▼
                agents/multi_agent_graph.py (LangGraph)

            ┌──── kpi_agent ──── kpi_analyst_agent (LLM) ─┐
   START ───┼──── anomaly_agent ──────────────────────────┼── report_agent (LLM) ── END
            └──── forecast_agent ─────────────────────────┘
                     │  une seule session MCP partagée (JSON-RPC sur stdio)
                     ▼
            mcp_server/server.py (FastMCP, sous-processus)
              profile_active_dataset · get_kpis · detect_dataset_anomalies
              forecast_dataset_metric · run_readonly_sql · validate_sql
                     │
                     ▼
            Base SQLite propre à chaque dataset (services/dataset_service.py)
```

## Choix techniques

**Exécution parallèle.** Les trois agents de données sont indépendants :
LangGraph les démarre simultanément. `kpi_analyst_agent` part dès que les KPI
sont prêts. `report_agent` est un nœud de jointure, déclenché seulement quand
ses trois prédécesseurs ont terminé. Sur le fichier e-commerce d'exemple,
les trois branches représentent environ 1,8 s de travail exécutées en 0,6 s.

**Une session MCP persistante.** `MCPSession` garde un seul sous-processus
serveur pour tout le pipeline. La session asynchrone vit dans une boucle
asyncio dédiée, sur un thread ; les nœuds synchrones y soumettent leurs
appels. JSON-RPC multiplexant les requêtes par identifiant, les agents
parallèles partagent la session sans verrou. Mesuré : 4 appels d'outils en
1,8 s, contre 7,5 s avec un sous-processus par appel. L'API ponctuelle
`MCPBIClient` reste disponible.

**État robuste aux exécutions parallèles.** Les erreurs passent par un
reducer `operator.add` et les durées par un reducer de fusion, au lieu de
muter l'état : deux agents qui échouent en même temps sont tous deux signalés.

**Streaming instrumenté.** Chaque nœud émet un événement `start` sur le canal
`custom` de LangGraph et mesure sa durée. Le flux SSE relaie `session`,
`start`, `done` et `complete`, avec des signaux keep-alive toutes les 10 s
pour que les proxys ne coupent pas la connexion pendant un appel LLM.

**État côté serveur.** Le cookie ne contient qu'un identifiant opaque.
Métadonnées, historique SQL et rapports sont des fichiers JSON écrits de façon
atomique. Avant, un rapport IA de quelques paragraphes dépassait la limite de
4 Ko du cookie et faisait perdre le dataset sans message.

**Analyse mise en cache** sur l'empreinte du fichier (chemin, date, taille) :
profil, KPI et graphiques ne sont recalculés que si le dataset change.

**Anomalies sans quota.** L'ancien réglage (`contamination=0.1`) signalait
toujours 10 % des lignes, même sur des données saines. L'agent combine
désormais le score d'Isolation Forest (barrière de Tukey Q1 − 3 IQR) et un
z-score robuste par colonne (> 5). Sur 3 000 tirages gaussiens propres :
0 anomalie ; avec 15 anomalies injectées : 15. Chaque ligne signalée est
expliquée (« unit_price = 49 999,99, médiane 545,46 »).

**Qualité cellule par cellule.** La section « Données et qualité » compte
les valeurs manquantes et aberrantes, indique pour chaque colonne les numéros
de lignes concernées et la plage normale, et surligne chaque cellule dans un
tableau (« lignes à problème » ou 20 premières lignes). Après un nettoyage,
deux onglets comparent le fichier d'origine et le fichier nettoyé. Une valeur
est aberrante hors de [Q1 − 3 IQR ; Q3 + 3 IQR] ; la règle est unique
(`agents/outliers.py`) et partagée par le profileur, le nettoyeur et
l'affichage. La barrière 1,5 IQR, utilisée auparavant, signalait 1 154 valeurs
plausibles sur un jeu de 5 500 patients, dont chaque hospitalisation d'une
colonne majoritairement à zéro.

**Mesures et séries justes.** Les noms de colonnes sont analysés par mots
entiers (`agents/semantics.py`) : un revenu mensuel, un âge ou un prix
unitaire sont moyennés, jamais additionnés ; `nombre_medicaments` n'est plus
pris pour un nom de personne. Les mois incomplets en début ou fin de série
sont écartés des graphiques et de la prévision (`agents/timeseries.py`), ce
qui supprime les fausses chutes de fin de courbe.

**Ingestion tolérante.** Encodage et séparateur CSV détectés ; lignes de titre
au-dessus des en-têtes Excel ignorées automatiquement (courant dans les
exports métier).

**Sécurité.** SQL en lecture seule à trois niveaux (validation de la
politique, validation contre le schéma réel, connexion SQLite `mode=ro`),
protection CSRF, CSP `'self'` stricte (aucune ressource externe : Chart.js et
les polices IBM Plex sont auto-hébergés), cookies `HttpOnly`/`SameSite`.

**Amélioration progressive.** Sans JavaScript, chaque action fonctionne par
formulaire classique. `static/app.js` (module ES, sans bundler) intercepte SQL,
questions et pipeline pour les exécuter via l'API et le flux SSE.

## Démarrage rapide

Prérequis : Python 3.11+ et, pour les étapes rédigées par IA, soit
[Ollama](https://ollama.com) en local, soit une clé gratuite
[Groq](https://console.groq.com/keys).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env               # puis renseignez FLASK_SECRET_KEY
python -c "import secrets; print(secrets.token_hex(32))"

# LLM local (par défaut)
ollama pull qwen2.5:3b && ollama serve

python app_flask.py                # http://localhost:5000
```

Sans LLM disponible, tout fonctionne sauf la rédaction : KPI, anomalies,
prévision, SQL et PDF restent disponibles, et l'interface indique comment
démarrer le modèle.

Explorer le serveur MCP seul, avec l'inspecteur officiel :

```bash
mcp dev mcp_server/server.py
```

Raccourcis de l'interface : `Ctrl K` palette de commandes, `Ctrl Entrée`
exécuter le SQL, `Entrée` envoyer une question.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | État du service, fournisseur LLM, agents |
| GET | `/api/mcp/tools` | Outils découverts dynamiquement sur le serveur MCP |
| POST | `/api/sql` | `{"query": ...}` : SQL en lecture seule, 1 000 lignes max |
| POST | `/api/ask` | `{"question": ...}` : question → SQL validé → résultat |
| POST | `/api/ask/reset` | Efface la mémoire conversationnelle |
| GET | `/api/pipeline/stream` | Pipeline en direct (`text/event-stream`) |
| POST | `/api/agent/goal` | `{"goal": ...}` : enregistre un objectif, renvoie un `run_id` à usage unique |
| GET | `/api/agent/stream?run=<run_id>` | Exécution agentique en direct (SSE) : `plan`, `thought`, `tool_call`, `tool_result`, `self_check`, `critique`, `final`, `complete` |
| GET | `/api/agent/history` | Mémoire de l'agent (tours précédents) |
| POST | `/api/agent/reset` | Efface cette mémoire |
| GET | `/api/agent/specialists` | Catalogue des spécialistes |

Les routes POST exigent l'en-tête `X-CSRF-Token` (valeur fournie dans la
balise `<meta name="csrf-token">` de la page).

Exemple de flux SSE :

```
event: session   data: {"status": "ready", "startup_ms": 1617.3}
event: start     data: {"agent": "kpi_agent"}
event: start     data: {"agent": "anomaly_agent"}
event: start     data: {"agent": "forecast_agent"}
event: done      data: {"agent": "anomaly_agent", "duration_ms": 186.3, "errors": []}
...
event: complete  data: {"total_ms": 2284.3, "mcp_calls": 4, "result": {...}}
```

## Tests et qualité

```bash
pytest                              # 107 tests, unitaires et intégration
pytest -m "not integration"         # sans sous-processus MCP
pytest --cov --cov-report=term-missing
ruff check . && ruff format --check .
```

La suite couvre notamment :

- le serveur MCP de bout en bout, par une vraie session client-serveur, y
  compris 4 appels parallèles sur une session unique ;
- la topologie du graphe avec une fausse session : parallélisme mesuré,
  jointure, conservation des erreurs parallèles, dégradation si le LLM tombe ;
- l'ordre des événements du flux SSE ;
- la sécurité : écritures SQL rejetées, CSRF, en-têtes, taille du cookie ;
- des régressions corrigées : aberrantes en excès (règle 1,5 IQR, IQR nul),
  import de PyTorch par langchain-core < 1.6, quota fixe de 10 % d'anomalies, revenu mensuel
  additionné, mois incomplets, plantage PyTorch via le tokenizer de langchain,
  montant calculé sur le prix unitaire, en-têtes Excel décalés, durées prises
  pour des dates, appel LLM redondant lors de l'export PDF.

La CI GitHub Actions (`.github/workflows/ci.yml`) exécute lint et tests sur
Python 3.11 et 3.12, puis construit l'image Docker.

## Déploiement

**Docker.** Image multi-étapes, utilisateur non root, contrôle de santé sur
`/api/health` :

```bash
docker compose up --build
```

**Render (gratuit).** New → Blueprint, sélectionnez le dépôt : `render.yaml`
configure tout (`LLM_PROVIDER=groq`, cookies sécurisés). Renseignez
`GROQ_API_KEY` quand Render la demande. Le système de fichiers du plan gratuit
est éphémère : les datasets importés disparaissent au redéploiement.

Gunicorn tourne avec des workers `gthread` : un flux SSE occupe un thread,
pas un worker entier. Avec des workers synchrones, chaque pipeline en cours
bloquerait un worker.

## Structure du projet

```
app_flask.py          Point d'entrée WSGI (gunicorn app_flask:app)
web/                  Fabrique d'application, pages, API, sécurité, filtres
agents/               Agents (KPI, anomalies, prévision, SQL, rapports) et graphe LangGraph
agents/agentic/       Agent autonome : superviseur, ReAct, outils MCP, garde-fous, critique, mémoire
evals/                Banc d'évaluation agentique (scénarios à vérité terrain calculée)
mcp_server/           Serveur MCP et client (session persistante + appels ponctuels)
services/             Datasets, espace de travail serveur, analyse en cache, SQLite
utils/                Configuration, fournisseur LLM
templates/, static/   Interface (HTML, CSS, module JS, Chart.js et polices auto-hébergés)
tests/                Suite pytest
legacy/               Prototypes historiques (Streamlit, PostgreSQL) et code inutilisé,
                      conservés pour référence ; dépendances dans legacy/requirements-legacy.txt
```

## Dépannage

**`WinError 1114 … torch\lib\c10.dll`** lors d'une question ou d'une
synthèse. L'application n'utilise pas PyTorch. Mais langchain-core < 1.6
importe `transformers` dès son chargement et n'intercepte que `ImportError` ;
si `transformers` est installé avec un PyTorch défectueux, l'import lève un
`OSError` et tous les agents de langage tombent. Deux protections :
`requirements.txt` exige `langchain-core>=1.6` (import paresseux), et
`utils/runtime_guards.py` marque `transformers` comme absent avant tout import
de langchain, quelle que soit la version. Pour réactiver `transformers` :
`BI_ALLOW_TRANSFORMERS=1`.

**« Modèle de langage indisponible ».** Le témoin en bas de la navigation
interroge réellement Ollama (`/api/tags`) toutes les 20 s : lancez
`ollama serve` et `ollama pull qwen2.5:3b`, l'interface se met à jour seule.

## Limites connues et pistes

- **Agent autonome.** Le contrôle d'ancrage vérifie les chiffres et leurs
  attributions, pas les affirmations qualitatives (« aucune valeur
  manquante » peut être faux sans être détecté). Avec Ollama, les
  spécialistes parallèles font la queue (`OLLAMA_NUM_PARALLEL=1` par
  défaut) : comptez 2 à 4 minutes par objectif avec un modèle 3B sur CPU,
  quelques secondes avec Groq. La mémoire (`InMemorySaver`) est perdue au
  redémarrage ; `SqliteSaver`/`PostgresSaver` la rendraient persistante
  sans autre changement. Pas encore de validation humaine (*human in the
  loop*) avant une action : les outils sont tous en lecture seule.

- Le démarrage du serveur MCP (import de pandas et scikit-learn) prend 1,5 à
  4 s par exécution du pipeline. Un pool de sessions maintenu entre les
  requêtes supprimerait ce coût.
- L'état des espaces de travail est stocké en fichiers locaux : pour plusieurs
  instances derrière un équilibreur, il faudrait Redis ou une base partagée.
- Sur des montants très asymétriques, l'histogramme reste concentré sur les
  premières barres malgré le découpage aux percentiles 1–99 : une échelle
  logarithmique serait plus lisible.
- La sémantique des colonnes repose sur un vocabulaire français et anglais :
  un nom de colonne inhabituel peut être mal classé (somme au lieu de
  moyenne). La correction se fait dans `agents/semantics.py`.
- La prévision est une régression linéaire mensuelle : volontairement simple,
  elle ne modélise pas la saisonnalité.

## Historique de la version 2

- Correction de compatibilité : `mcp==1.9.4` ne s'importe plus avec pydantic
  2.14, ce qui cassait le serveur MCP sur toute installation fraîche. Passage
  à `mcp>=1.30,<2`.
- Pipeline parallèle, session MCP persistante, streaming SSE instrumenté.
- État serveur à la place du cookie, cache d'analyse, CSRF et CSP.
- Nouvelle interface : schéma du pipeline animé, palette de commandes,
  assistant conversationnel, éditeur SQL, thèmes clair et sombre.
- Ingestion Excel tolérante, choix de la mesure métier pour KPI, graphiques
  et suggestions, formats numériques français.
- Messages d'erreur LLM indiquant la correction à apporter.
- Dépendances bornées, code mort déplacé dans `legacy/`, Docker multi-étapes,
  CI, ruff.
