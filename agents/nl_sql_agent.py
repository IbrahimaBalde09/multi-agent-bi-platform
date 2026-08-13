from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from agents.conversation_agent import history_to_prompt
from agents.query_validator import validate_against_database
from utils.llm_provider import invoke_llm


def _quote_identifier(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def get_database_schema(
    database_path: str | Path,
    table_name: str = "dataset",
) -> dict[str, Any]:
    database_path = Path(database_path)

    if not database_path.exists():
        raise FileNotFoundError(
            f"Base SQLite introuvable : {database_path}"
        )

    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            f"PRAGMA table_info({_quote_identifier(table_name)})"
        ).fetchall()

    if not rows:
        raise ValueError(
            f"La table '{table_name}' est introuvable ou vide."
        )

    return {
        "table_name": table_name,
        "columns": [
            {
                "name": row[1],
                "type": row[2] or "TEXT",
                "not_null": bool(row[3]),
                "primary_key": bool(row[5]),
            }
            for row in rows
        ],
    }


def _schema_to_prompt(schema: dict[str, Any]) -> str:
    lines = [
        f'- "{column["name"]}" ({column["type"]})'
        for column in schema["columns"]
    ]

    return (
        f'Table disponible : "{schema["table_name"]}"\n'
        "Colonnes disponibles :\n"
        + "\n".join(lines)
    )


def _clean_llm_response(response: str) -> str:
    sql = str(response or "").strip()
    sql = re.sub(
        r"^```(?:sql)?\s*",
        "",
        sql,
        flags=re.IGNORECASE,
    )
    sql = re.sub(r"\s*```$", "", sql)
    sql = sql.strip()

    match = re.search(
        r"\b(SELECT|WITH)\b",
        sql,
        flags=re.IGNORECASE,
    )

    if match:
        sql = sql[match.start():]

    return sql.strip()



def question_to_sql(
    question: str,
    database_path: str | Path,
    table_name: str = "dataset",
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    question = str(question or "").strip()

    if not question:
        raise ValueError("La question ne peut pas être vide.")

    schema = get_database_schema(
        database_path=database_path,
        table_name=table_name,
    )

    conversation_context = history_to_prompt(
        conversation_history
    )

    prompt = f"""
Tu es un expert SQLite spécialisé en Business Intelligence.

{_schema_to_prompt(schema)}

Traduis la question de l'utilisateur en une seule requête SQLite.

Règles impératives :
- Réponds uniquement avec la requête SQL.
- N'utilise aucun bloc Markdown.
- N'ajoute aucune explication.
- Utilise exclusivement la table "{table_name}".
- Utilise exclusivement les colonnes réellement disponibles.
- Entoure les noms de table et de colonnes avec des guillemets doubles.
- La requête doit commencer par SELECT ou WITH.
- N'utilise jamais INSERT, UPDATE, DELETE, DROP, ALTER, CREATE ou PRAGMA.
- Pour une demande de classement, utilise ORDER BY et une limite raisonnable.
- Pour une agrégation, donne un alias clair à la mesure calculée.
- Pour les dates SQLite, utilise strftime().
- Ne suppose jamais l'existence d'une colonne absente du schéma.

Historique conversationnel récent :
{conversation_context}

Consigne de contexte :
- Si la question actuelle est une suite courte comme « seulement en 2025 »,
  « trie décroissant », « ajoute la région » ou « limite à 5 », adapte la
  dernière requête SQL validée.
- Si la question change clairement de sujet, ignore l'ancienne requête.
- Le schéma réel reste toujours prioritaire sur l'historique.

Question actuelle de l'utilisateur :
{question}
""".strip()

    response = invoke_llm(prompt)
    sql = _clean_llm_response(response)

    return validate_against_database(
        query=sql,
        database_path=database_path,
        allowed_tables={table_name},
    )
