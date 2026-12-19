"""Единый бюджет контекста для RAG- и DB-инструментов.

RAG- и DB-конфигурации получают одинаковый лимит символов на все наблюдения
инструментов (по умолчанию 6000). Функция :func:`fit_payload` упаковывает
результат инструмента в компактный JSON, убирая/усекая элементы, чтобы не
превысить остаток бюджета.
"""

from __future__ import annotations

import json
from typing import Any


def compact_json(payload: Any) -> str:
    """Сериализовать JSON компактно (без пробелов), сохраняя кириллицу."""

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def fit_payload(payload: dict[str, Any], max_chars: int) -> tuple[dict[str, Any], str]:
    """Вписать *payload* в *max_chars* символов.

    Возвращает ``(fitted_payload, json_text)``. Если в payload есть список
    ``items``, из него оставляются первые элементы, помещающиеся в бюджет;
    при усечении выставляются ``truncated=True`` и ``omitted_items``. Если не
    помещается даже минимальный ответ, возвращается короткая заглушка.
    """

    budget = max(0, int(max_chars))
    if budget < 2:
        return {}, ""

    base = {k: v for k, v in payload.items() if k != "items"}
    items = list(payload.get("items") or [])

    candidate = dict(base)
    candidate["items"] = items
    candidate["truncated"] = False
    text = compact_json(candidate)
    if len(text) <= budget:
        return candidate, text

    kept: list[Any] = []
    for item in items:
        trial = dict(base)
        trial["items"] = kept + [item]
        trial["truncated"] = True
        trial_text = compact_json(trial)
        if len(trial_text) <= budget:
            kept.append(item)
        else:
            break

    if kept:
        fitted = dict(base)
        fitted["items"] = kept
        fitted["truncated"] = True
        fitted["omitted_items"] = len(items) - len(kept)
        fitted_text = compact_json(fitted)
        if len(fitted_text) <= budget:
            return fitted, fitted_text

    fallback: dict[str, Any] = {
        "tool": payload.get("tool", ""),
        "truncated": True,
        "items": [],
    }
    if "query" in payload:
        fallback["query"] = payload["query"]
    fallback["note"] = "недостаточно бюджета контекста для результата инструмента"
    fallback_text = compact_json(fallback)
    if len(fallback_text) <= budget:
        return fallback, fallback_text

    short = {"tool": payload.get("tool", ""), "truncated": True, "items": []}
    short_text = compact_json(short)
    if len(short_text) <= budget:
        return short, short_text

    minimal = {"truncated": True}
    minimal_text = compact_json(minimal)
    if len(minimal_text) <= budget:
        return minimal, minimal_text

    return {}, "{}" if budget >= 2 else ""
