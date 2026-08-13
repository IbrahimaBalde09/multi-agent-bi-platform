from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Iterable


FORBIDDEN_SQL_KEYWORDS = {
    "alter",
    "analyze",
    "attach",
    "create",
    "delete",
    "detach",
    "drop",
    "insert",
    "pragma",
    "reindex",
    "release",
    "replace",
    "rollback",
    "savepoint",
    "transaction",
    "truncate",
    "update",
    "vacuum",
}

ALLOWED_FIRST_KEYWORDS = {"select", "with"}


def clean_sql_query(query: str) -> str:
    """Nettoie une requête SQL éventuellement générée par un LLM."""
    if not isinstance(query, str):
        raise TypeError("La requête SQL doit être une chaîne de caractères.")

    cleaned = query.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _contains_sql_comment(query: str) -> bool:
    """Détecte les commentaires SQL hors chaînes de caractères."""
    index = 0
    quote: str | None = None

    while index < len(query):
        char = query[index]

        if quote:
            if char == quote:
                if index + 1 < len(query) and query[index + 1] == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue

        if char in {"'", '"', "`"}:
            quote = char
            index += 1
            continue

        if char == "[":
            quote = "]"
            index += 1
            continue

        if query.startswith("--", index) or query.startswith("/*", index):
            return True

        index += 1

    return False


def _split_sql_statements(query: str) -> list[str]:
    """Découpe les instructions SQL sans casser les points-virgules dans les chaînes."""
    statements: list[str] = []
    current: list[str] = []
    quote: str | None = None
    index = 0

    while index < len(query):
        char = query[index]

        if quote:
            current.append(char)
            if char == quote:
                if index + 1 < len(query) and query[index + 1] == quote:
                    current.append(query[index + 1])
                    index += 2
                    continue
                quote = None
            index += 1
            continue

        if char in {"'", '"', "`"}:
            quote = char
            current.append(char)
        elif char == "[":
            quote = "]"
            current.append(char)
        elif char == ";":
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
        else:
            current.append(char)

        index += 1

    trailing = "".join(current).strip()
    if trailing:
        statements.append(trailing)

    return statements


def validate_sql_syntax_and_policy(query: str) -> str:
    """
    Vérifie la politique de sécurité indépendante de la base.

    Retourne la requête nettoyée lorsqu'elle est valide.
    """
    cleaned = clean_sql_query(query)

    if not cleaned:
        raise ValueError("La requête SQL ne peut pas être vide.")

    if _contains_sql_comment(cleaned):
        raise ValueError("Les commentaires SQL ne sont pas autorisés.")

    statements = _split_sql_statements(cleaned)
    if len(statements) != 1:
        raise ValueError("Une seule requête SQL est autorisée.")

    cleaned = statements[0]
    first_keyword_match = re.match(r"^\s*([a-zA-Z]+)", cleaned)

    if not first_keyword_match:
        raise ValueError("La requête SQL est invalide.")

    first_keyword = first_keyword_match.group(1).lower()
    if first_keyword not in ALLOWED_FIRST_KEYWORDS:
        raise ValueError("Seules les requêtes SELECT et WITH sont autorisées.")

    tokens = set(re.findall(r"\b[a-zA-Z_]+\b", cleaned.lower()))
    forbidden = sorted(tokens & FORBIDDEN_SQL_KEYWORDS)

    if forbidden:
        raise ValueError(
            "Instruction SQL interdite : " + ", ".join(forbidden)
        )

    return cleaned


def get_database_tables(database_path: str | Path) -> set[str]:
    """Retourne les tables et vues disponibles dans la base SQLite."""
    path = Path(database_path)
    if not path.exists():
        raise FileNotFoundError(f"Base de données introuvable : {path}")

    uri = f"file:{path.resolve()}?mode=ro"

    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type IN ('table', 'view')
              AND name NOT LIKE 'sqlite_%'
            """
        ).fetchall()

    return {str(row[0]) for row in rows}


def get_table_columns(database_path: str | Path, table_name: str) -> set[str]:
    """Retourne les noms de colonnes réels d'une table SQLite."""
    path = Path(database_path)
    uri = f"file:{path.resolve()}?mode=ro"

    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            f'PRAGMA table_info("{table_name}")'
        ).fetchall()

    return {str(row[1]) for row in rows}


def _referenced_quoted_identifiers(query: str) -> set[str]:
    """
    Identifiants entre guillemets doubles réellement lus comme colonnes.

    Exclut les alias définis via AS "alias", qui introduisent un nouveau nom
    plutôt que de référencer une colonne existante.
    """
    without_aliases = re.sub(r'(?i)\bAS\s+"([^"]+)"', " ", query)
    return set(re.findall(r'"([^"]+)"', without_aliases))


def check_referenced_columns_exist(
    query: str,
    database_path: str | Path,
    table_name: str,
) -> None:
    """
    Vérifie que toute colonne entre guillemets doubles référencée dans la
    requête existe réellement dans la table.

    Nécessaire car SQLite retombe silencieusement sur une chaîne littérale
    quand un identifiant entre guillemets doubles ne correspond à aucune
    colonne connue (comportement hérité de compatibilité MySQL) : sans cette
    vérification explicite, une requête générée par le SQL Agent (IA) avec un
    nom de colonne halluciné ne lèverait aucune erreur et renverrait un
    résultat trompeur au lieu d'échouer clairement.
    """
    referenced = _referenced_quoted_identifiers(query)
    known_columns = get_table_columns(database_path, table_name)
    unknown = referenced - known_columns - {table_name}

    if unknown:
        raise ValueError(
            "Colonne(s) inconnue(s) référencée(s) : "
            + ", ".join(sorted(unknown))
            + f". Colonnes disponibles dans « {table_name} » : "
            + ", ".join(sorted(known_columns))
        )


def validate_against_database(
    query: str,
    database_path: str | Path,
    allowed_tables: Iterable[str] | None = None,
) -> str:
    """
    Vérifie les tables, colonnes et fonctions en demandant à SQLite
    de préparer la requête sans l'exécuter.
    """
    cleaned = validate_sql_syntax_and_policy(query)
    path = Path(database_path)

    if not path.exists():
        raise FileNotFoundError(f"Base de données introuvable : {path}")

    available_tables = get_database_tables(path)
    allowed = set(allowed_tables or available_tables)

    unknown_allowed_tables = allowed - available_tables
    if unknown_allowed_tables:
        raise ValueError(
            "Table autorisée introuvable : "
            + ", ".join(sorted(unknown_allowed_tables))
        )

    if len(allowed) == 1:
        check_referenced_columns_exist(
            query=cleaned,
            database_path=path,
            table_name=next(iter(allowed)),
        )

    uri = f"file:{path.resolve()}?mode=ro"

    try:
        with sqlite3.connect(uri, uri=True) as connection:
            denied_actions = {
                sqlite3.SQLITE_CREATE_INDEX,
                sqlite3.SQLITE_CREATE_TABLE,
                sqlite3.SQLITE_CREATE_TEMP_INDEX,
                sqlite3.SQLITE_CREATE_TEMP_TABLE,
                sqlite3.SQLITE_CREATE_TEMP_TRIGGER,
                sqlite3.SQLITE_CREATE_TEMP_VIEW,
                sqlite3.SQLITE_CREATE_TRIGGER,
                sqlite3.SQLITE_CREATE_VIEW,
                sqlite3.SQLITE_DELETE,
                sqlite3.SQLITE_DROP_INDEX,
                sqlite3.SQLITE_DROP_TABLE,
                sqlite3.SQLITE_DROP_TEMP_INDEX,
                sqlite3.SQLITE_DROP_TEMP_TABLE,
                sqlite3.SQLITE_DROP_TEMP_TRIGGER,
                sqlite3.SQLITE_DROP_TEMP_VIEW,
                sqlite3.SQLITE_DROP_TRIGGER,
                sqlite3.SQLITE_DROP_VIEW,
                sqlite3.SQLITE_INSERT,
                sqlite3.SQLITE_PRAGMA,
                sqlite3.SQLITE_REINDEX,
                sqlite3.SQLITE_TRANSACTION,
                sqlite3.SQLITE_UPDATE,
                sqlite3.SQLITE_ATTACH,
                sqlite3.SQLITE_DETACH,
                sqlite3.SQLITE_ALTER_TABLE,
            }

            def authorizer(
                action_code: int,
                arg1: str | None,
                arg2: str | None,
                database_name: str | None,
                trigger_name: str | None,
            ) -> int:
                if action_code in denied_actions:
                    return sqlite3.SQLITE_DENY

                if action_code == sqlite3.SQLITE_READ:
                    table_name = arg1 or ""
                    if table_name.startswith("sqlite_"):
                        return sqlite3.SQLITE_DENY
                    if table_name and table_name not in allowed:
                        return sqlite3.SQLITE_DENY

                return sqlite3.SQLITE_OK

            connection.set_authorizer(authorizer)
            connection.execute("EXPLAIN QUERY PLAN " + cleaned).fetchall()

    except sqlite3.DatabaseError as exception:
        message = str(exception)
        if "not authorized" in message.lower():
            raise ValueError(
                "La requête tente d'accéder à une table ou une opération non autorisée."
            ) from exception
        raise ValueError(f"Requête SQL invalide : {message}") from exception

    return cleaned


def apply_result_limit(query: str, max_rows: int) -> str:
    """
    Encapsule la requête pour imposer une limite réelle côté SQLite.
    Une ligne supplémentaire est demandée afin de détecter la troncature.
    """
    if max_rows <= 0:
        raise ValueError("max_rows doit être supérieur à zéro.")

    cleaned = validate_sql_syntax_and_policy(query)
    return (
        "SELECT * FROM (\n"
        f"{cleaned}\n"
        f") AS __validated_query LIMIT {int(max_rows) + 1}"
    )
