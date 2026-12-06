"""Filtres Jinja de mise en forme (conventions françaises)."""

from __future__ import annotations

from typing import Any

from flask import Flask

NARROW_NBSP = "\u202f"


def fmt_number(value: Any, decimals: int = 0) -> str:
    if value is None or value == "":
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1_000_000_000:
        return f"{number / 1_000_000_000:.1f}".replace(".", ",") + f"{NARROW_NBSP}Md"
    if abs(number) >= 1_000_000:
        return f"{number / 1_000_000:.1f}".replace(".", ",") + f"{NARROW_NBSP}M"
    formatted = f"{number:,.{decimals}f}"
    return formatted.replace(",", NARROW_NBSP).replace(".", ",")


def fmt_value(value: Any) -> str:
    """Nombre sans décimales inutiles : 75 -> « 75 », 49999.99 -> « 49 999,99 »."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—" if value is None else str(value)
    return fmt_number(number, 0 if number.is_integer() else 2)


def fmt_ms(value: Any) -> str:
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return "—"
    if ms >= 1000:
        return f"{ms / 1000:.1f}".replace(".", ",") + f"{NARROW_NBSP}s"
    return f"{ms:.0f}{NARROW_NBSP}ms"


def init_filters(app: Flask) -> None:
    app.jinja_env.filters["num"] = fmt_number
    app.jinja_env.filters["ms"] = fmt_ms
    app.jinja_env.filters["val"] = fmt_value
