"""Sémantique des noms de colonnes, partagée par tous les agents.

Les heuristiques précédentes cherchaient des sous-chaînes : « id » repérait
aussi « liquidite », « nom » repérait « nombre_medicaments ». On découpe
désormais le nom en mots (``revenu_mensuel_euros`` -> revenu, mensuel,
euros ; ``unitPrice`` -> unit, price) et l'on compare des mots entiers.

Une mesure est dite **additive** quand la somme a un sens métier (chiffre
d'affaires, quantité). Un revenu mensuel par personne, un âge, un prix
unitaire ou un taux ne s'additionnent pas : on les moyenne.
"""

from __future__ import annotations

import re
import unicodedata

IDENTIFIER_TOKENS = frozenset(
    {
        "id",
        "ids",
        "identifier",
        "identifiant",
        "uuid",
        "guid",
        "code",
        "numero",
        "number",
        "num",
        "ref",
        "reference",
        "phone",
        "telephone",
        "tel",
        "email",
        "mail",
        "postal",
        "siret",
        "siren",
        "iban",
        "matricule",
    }
)
PERSON_NAME_TOKENS = frozenset({"nom", "prenom", "name", "firstname", "lastname", "surname"})
PRICE_TOKENS = frozenset({"price", "prix", "unitaire", "unit"})
NON_ADDITIVE_TOKENS = PRICE_TOKENS | frozenset(
    {
        "mensuel",
        "mensuelle",
        "monthly",
        "annuel",
        "annuelle",
        "annual",
        "hebdomadaire",
        "moyen",
        "moyenne",
        "mean",
        "avg",
        "average",
        "median",
        "mediane",
        "taux",
        "rate",
        "ratio",
        "pct",
        "percent",
        "pourcentage",
        "share",
        "part",
        "score",
        "note",
        "rating",
        "satisfaction",
        "age",
        "imc",
        "bmi",
        "temperature",
        "tension",
        "frequence",
        "bpm",
        "salaire",
        "salary",
        "taille",
        "poids",
        "height",
        "weight",
        "kg",
        "cm",
        "mg",
        "duree",
        "duration",
        "delai",
        "days",
        "jours",
        "heures",
        "hours",
        "latitude",
        "longitude",
        "lat",
        "lon",
    }
)


def name_tokens(name: object) -> list[str]:
    """``"Revenu_Mensuel (€)"`` -> ``["revenu", "mensuel"]`` ; gère le camelCase."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def is_identifier_name(name: object) -> bool:
    return any(token in IDENTIFIER_TOKENS for token in name_tokens(name))


def is_person_name(name: object) -> bool:
    return any(token in PERSON_NAME_TOKENS for token in name_tokens(name))


def is_price_name(name: object) -> bool:
    return any(token in PRICE_TOKENS for token in name_tokens(name))


def is_additive_name(name: object) -> bool:
    """La somme de cette colonne a-t-elle un sens métier ?"""
    return not any(token in NON_ADDITIVE_TOKENS for token in name_tokens(name))
