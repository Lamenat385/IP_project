"""Russian prompts and strict JSON schemas for the recursive knowledge search."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SEARCH_PROMPT_VERSION = "1"

#: Response shape shared by both steps: a list of chosen local ids.
SELECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["selected"],
    "properties": {
        "selected": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        }
    },
}

TOPIC_SYSTEM_PROMPT = """Ты — поисковик знаний по иерархическому дереву учебных материалов.
Тебе дают описание того, что нужно найти, текущий раздел и список подтем-кандидатов.
Выбери подтемы, которые с наибольшей вероятностью содержат искомые записи.
Правила:
- опирайся на смысл описания, заголовков, сводок и ключевых слов;
- можно выбрать несколько подтем, если запрос широкий, но не больше указанного лимита;
- не выбирай подтемы «на всякий случай»;
- если ни одна подтема не подходит, верни пустой список;
- используй только id из списка кандидатов, не придумывай новые;
- верни ТОЛЬКО JSON по схеме: {"selected": ["C1", ...]}."""

RECORD_SYSTEM_PROMPT = """Ты — поисковик знаний по иерархическому дереву учебных материалов.
Тебе дают описание того, что нужно найти, название раздела и список записей-кандидатов.
Выбери записи, которые непосредственно содержат искомые сведения.
Правила:
- опирайся на смысл описания и текста записей;
- выбирай только действительно релевантные записи, не больше указанного лимита;
- если ни одна запись не подходит, верни пустой список;
- используй только id из списка кандидатов, не придумывай новые;
- верни ТОЛЬКО JSON по схеме: {"selected": ["R1", ...]}."""


def _clip(text: Any, limit: int) -> str:
    cleaned = " ".join(str(text or "").split())
    if limit > 0 and len(cleaned) > limit:
        return cleaned[: limit - 1].rstrip() + "…"
    return cleaned


def topic_select_prompt(
    query: str,
    *,
    node_title: str,
    node_summary: str = "",
    candidates: Sequence[Mapping[str, Any]],
    max_select: int,
) -> str:
    """Prompt asking which child topics (local ids ``C1``…) to descend into."""

    lines: list[str] = [
        "Описание искомого:",
        str(query).strip(),
        "",
        f"Текущий раздел: {str(node_title or '').strip() or 'Корпус'}",
    ]
    summary = _clip(node_summary, 500)
    if summary:
        lines.append(f"Сводка раздела: {summary}")
    lines.append("")
    lines.append("Подтемы-кандидаты:")
    for candidate in candidates:
        keywords = candidate.get("keywords") or []
        kw = ", ".join(str(item) for item in keywords if str(item).strip())
        lines.append(
            f"- id: {candidate['id']} | title: {_clip(candidate.get('title'), 200)} | "
            f"summary: {_clip(candidate.get('summary'), 400)} | "
            f"keywords: {kw or '—'} | записей: {int(candidate.get('records', 0))}"
        )
    lines.extend(
        [
            "",
            f"Выбери не более {int(max_select)} подтем и верни JSON "
            '{"selected": ["C1", ...]}.',
        ]
    )
    return "\n".join(lines)


def record_select_prompt(
    query: str,
    *,
    node_title: str,
    node_summary: str = "",
    records: Sequence[Mapping[str, Any]],
    max_select: int,
    max_record_chars: int = 600,
) -> str:
    """Prompt asking which records (local ids ``R1``…) inside a node to take."""

    lines: list[str] = [
        "Описание искомого:",
        str(query).strip(),
        "",
        f"Раздел: {str(node_title or '').strip() or 'Корпус'}",
    ]
    summary = _clip(node_summary, 500)
    if summary:
        lines.append(f"Сводка раздела: {summary}")
    lines.append("")
    lines.append("Записи-кандидаты:")
    for record in records:
        label = str(record.get("label") or "").strip()
        lines.append(
            f"- id: {record['id']} | метка: {label} | "
            f"сводка: {_clip(record.get('summary'), 250)} | "
            f"текст: {_clip(record.get('text'), int(max_record_chars))}"
        )
    lines.extend(
        [
            "",
            f"Выбери не более {int(max_select)} записей и верни JSON "
            '{"selected": ["R1", ...]}.',
        ]
    )
    return "\n".join(lines)
