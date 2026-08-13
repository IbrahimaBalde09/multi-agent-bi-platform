from __future__ import annotations

from typing import Any


MAX_HISTORY_ITEMS = 6


def normalize_history(history: Any) -> list[dict[str, str]]:
    """Nettoie et limite l'historique conversationnel."""
    if not isinstance(history, list):
        return []

    cleaned: list[dict[str, str]] = []

    for item in history:
        if not isinstance(item, dict):
            continue

        question = str(item.get("question", "")).strip()
        sql = str(item.get("sql", "")).strip()

        if not question or not sql:
            continue

        cleaned.append(
            {
                "question": question[:1000],
                "sql": sql[:5000],
            }
        )

    return cleaned[-MAX_HISTORY_ITEMS:]


def add_exchange(
    history: Any,
    question: str,
    sql: str,
) -> list[dict[str, str]]:
    """Ajoute un échange à l'historique et conserve les plus récents."""
    current = normalize_history(history)

    question = str(question or "").strip()
    sql = str(sql or "").strip()

    if question and sql:
        current.append(
            {
                "question": question[:1000],
                "sql": sql[:5000],
            }
        )

    return current[-MAX_HISTORY_ITEMS:]


def history_to_prompt(history: Any) -> str:
    """Transforme l'historique en contexte compact pour le LLM."""
    current = normalize_history(history)

    if not current:
        return "Aucun échange précédent."

    blocks: list[str] = []

    for index, item in enumerate(current, start=1):
        blocks.append(
            f"Échange {index}\n"
            f"Question : {item['question']}\n"
            f"SQL validé : {item['sql']}"
        )

    return "\n\n".join(blocks)
