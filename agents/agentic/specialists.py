"""Registre des agents spécialistes.

Chaque spécialiste est défini par un rôle (prompt système), une liste
d'outils MCP autorisés (principe du moindre privilège) et des outils par
défaut, exécutés de façon déterministe si le modèle de langage est
indisponible.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Specialist:
    id: str
    label: str
    mission: str
    system_prompt: str
    allowed_tools: frozenset[str]
    default_tools: tuple[str, ...] = field(default_factory=tuple)
    # Au moins un de ces outils doit être appelé avant de conclure : c'est la
    # source de vérité du rôle (un auditeur qui n'a pas audité invente).
    required_tools: tuple[str, ...] = field(default_factory=tuple)
    max_steps: int = 6


_COMMON = """
Méthode (ReAct) : raisonne brièvement, appelle un outil, observe le résultat, puis
décide de l'étape suivante. Appelle d'abord describe_schema si tu dois écrire du SQL.
Tout classement, filtre ou agrégat par catégorie (« top 3 des X par Y », « total par région »)
EXIGE un appel à run_readonly_sql : les outils de synthèse (get_kpis, profils) ne contiennent
pas ces détails, et associer une valeur à une entité sans l'avoir lue est une faute.
N'invente aucun chiffre : chaque valeur que tu cites doit provenir d'un résultat d'outil.
Quand tu as assez d'éléments, réponds SANS appeler d'outil, en français, avec
3 à 6 constats chiffrés sous forme de puces, puis une ligne « Limites : … ».
"""

SPECIALISTS: dict[str, Specialist] = {
    s.id: s
    for s in (
        Specialist(
            id="analyste_kpi",
            label="Analyste KPI",
            mission="Indicateurs clés, segmentation, classements, contributions par catégorie.",
            system_prompt=(
                "Tu es l'analyste KPI d'une équipe de business intelligence. Tu mesures la "
                "performance : totaux, moyennes, répartitions, meilleurs et pires segments." + _COMMON
            ),
            allowed_tools=frozenset({"describe_schema", "get_kpis", "run_readonly_sql"}),
            default_tools=("get_kpis",),
        ),
        Specialist(
            id="auditeur_qualite",
            label="Auditeur qualité",
            mission="Qualité des données, valeurs manquantes, doublons, lignes anormales.",
            system_prompt=(
                "Tu es l'auditeur qualité des données. Tu évalues la fiabilité du jeu : "
                "valeurs manquantes, doublons, valeurs aberrantes, lignes anormales, et "
                "tu expliques leur impact sur les analyses." + _COMMON
            ),
            allowed_tools=frozenset(
                {"describe_schema", "profile_active_dataset", "detect_dataset_anomalies", "run_readonly_sql"}
            ),
            default_tools=("profile_active_dataset", "detect_dataset_anomalies"),
            required_tools=("detect_dataset_anomalies", "profile_active_dataset"),
        ),
        Specialist(
            id="previsionniste",
            label="Prévisionniste",
            mission="Tendances temporelles, saisonnalité observable, prévision de la prochaine période.",
            system_prompt=(
                "Tu es le prévisionniste. Tu analyses l'évolution dans le temps des métriques "
                "et tu projettes la prochaine période, en rappelant l'incertitude." + _COMMON
            ),
            allowed_tools=frozenset({"describe_schema", "forecast_dataset_metric", "run_readonly_sql"}),
            default_tools=("forecast_dataset_metric",),
            required_tools=("forecast_dataset_metric",),
        ),
    )
}


def catalog() -> list[dict[str, str]]:
    return [{"id": s.id, "label": s.label, "mission": s.mission} for s in SPECIALISTS.values()]
