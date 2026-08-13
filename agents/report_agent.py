from __future__ import annotations

import json
from typing import Any

from utils.llm_provider import invoke_llm


def _compact(value: Any, limit: int = 12000) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text[:limit]


def generate_report(
    summary: dict[str, Any],
    profile: dict[str, Any] | None,
    kpis: dict[str, Any] | None,
    dataset_name: str = "dataset",
) -> str:
    """Génère un rapport BI générique à partir du dataset actif."""
    prompt = f"""
Tu es un analyste senior en Business Intelligence.
Rédige en français un rapport professionnel, factuel et concis sur le dataset « {dataset_name} ».

Résumé du dataset :
{_compact(summary)}

Profil qualité :
{_compact(profile or {})}

KPI dynamiques :
{_compact(kpis or {})}

Structure obligatoire :
1. Résumé exécutif
2. Qualité des données
3. Indicateurs et tendances importantes
4. Risques ou points d'attention
5. Trois recommandations concrètes

Règles :
- Ne crée aucun chiffre absent des données fournies.
- Signale clairement lorsqu'une conclusion n'est pas possible.
- N'utilise pas de tableau Markdown.
- N'utilise AUCUN symbole de mise en forme Markdown (pas de #, pas de ##,
  pas de **, pas de tirets ou astérisques pour les listes). Écris les titres
  de section en texte normal (ex: "1. Résumé exécutif" suivi d'un saut de
  ligne), et les listes sous forme de phrases numérotées classiques
  (ex: "1. Première recommandation.").
- Reste entre 350 et 700 mots.
""".strip()

    return invoke_llm(prompt).strip()
