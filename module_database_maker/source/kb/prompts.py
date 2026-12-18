"""Russian prompts and strict JSON schemas for the knowledge tree builder.

Every prompt asks the model for a single strict JSON object matching the
corresponding schema and forbids any prose or markdown outside JSON.  The
prompt builders are pure functions returning the user-message text; the schema
constants are passed separately to ``chat_json(schema=...)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

KB_PROMPT_VERSION = "2"

# --------------------------------------------------------------------------- #
# Strict JSON schemas (OpenAI ``response_format.json_schema`` compatible)
# --------------------------------------------------------------------------- #

TOPICS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["topics"],
    "properties": {
        "topics": {
            "type": "array",
            "minItems": 1,
            "maxItems": 15,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "summary", "keywords"],
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "summary": {"type": "string", "minLength": 1},
                    "keywords": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 8,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
        }
    },
}

ASSIGN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assignments"],
    "properties": {
        "assignments": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "topic"],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "topic": {"type": "string", "minLength": 1},
                },
            },
        }
    },
}

MATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["pair", "same"],
                "properties": {
                    "pair": {"type": "string", "minLength": 1},
                    "same": {"type": "boolean"},
                },
            },
        }
    },
}

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "keywords"],
    "properties": {
        "summary": {"type": "string", "minLength": 1},
        "keywords": {
            "type": "array",
            "minItems": 3,
            "maxItems": 8,
            "items": {"type": "string", "minLength": 1},
        },
    },
}

# --------------------------------------------------------------------------- #
# Prompt helpers
# --------------------------------------------------------------------------- #


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _bullet_lines(items: Sequence[str], empty: str = "- (нет)") -> str:
    if not items:
        return empty
    return "\n".join(items)


def _json_hint(example: str) -> str:
    return (
        "Формат ответа — строго один JSON-объект по схеме:\n"
        f"{example}\n"
        "Верни ТОЛЬКО JSON. Никаких пояснений, markdown-ограждений или текста "
        "вне JSON."
    )


# --------------------------------------------------------------------------- #
# Prompt builders
# --------------------------------------------------------------------------- #


def propose_topics_prompt(
    samples: Sequence[str],
    *,
    min_topics: int,
    max_topics: int,
    context: str = "",
) -> str:
    """Build the prompt asking for ``min_topics..max_topics`` top-level topics."""

    context_line = _text(context) or "верхний уровень корпуса"
    numbered = [
        f"{index}. {_text(sample)}"
        for index, sample in enumerate(samples, start=1)
        if _text(sample)
    ]
    samples_block = _bullet_lines(numbered, "- (примеров нет)")
    return (
        "Ты строишь семантическое дерево знаний по корпусу атомарных записей.\n"
        f"Контекст: {context_line}.\n\n"
        f"Предложи от {min_topics} до {max_topics} крупных тем, которые покрывают "
        "содержимое фрагментов ниже и делят его на осмысленные разделы.\n"
        "Требования к каждой теме:\n"
        "- title — короткий заголовок на русском, без нумерации, без префиксов "
        "вроде «Тема 1:» и без знаков списка;\n"
        "- summary — 1–2 предложения о содержании темы;\n"
        "- keywords — от 3 до 8 ключевых слов или коротких словосочетаний;\n"
        "- все значения (title, summary, keywords) пиши только на русском языке, "
        "не смешивай с английскими словами.\n"
        "- Темы не должны дублировать друг друга.\n"
        f"- Количество тем: от {min_topics} до {max_topics}.\n\n"
        f"Фрагменты корпуса (сводки записей):\n{samples_block}\n\n"
        + _json_hint(
            '{"topics": [{"title": "...", "summary": "...", '
            '"keywords": ["...", "...", "..."]}]}'
        )
    )


def assign_prompt(
    topics: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
) -> str:
    """Build the prompt assigning every item id to exactly one topic id."""

    topic_ids = [_text(topic.get("id")) for topic in topics]
    item_ids = [_text(item.get("id")) for item in items]

    topic_lines = [
        f"- id: {_text(topic.get('id'))} | title: {_text(topic.get('title'))} | "
        f"summary: {_text(topic.get('summary'))}"
        for topic in topics
    ]
    item_lines = [
        f"- id: {_text(item.get('id'))} | text: {_text(item.get('text'))}"
        for item in items
    ]
    topics_block = _bullet_lines(topic_lines)
    items_block = _bullet_lines(item_lines)
    topic_id_list = ", ".join(topic_ids) if topic_ids else "(нет тем)"
    item_id_list = ", ".join(item_ids) if item_ids else "(нет элементов)"

    return (
        "Ты распределяешь элементы по темам семантического дерева знаний.\n\n"
        "Темы (используй только эти id):\n"
        f"{topics_block}\n\n"
        f"Все id тем: {topic_id_list}.\n\n"
        "Элементы, которые нужно назначить:\n"
        f"{items_block}\n\n"
        f"Все id элементов: {item_id_list}.\n\n"
        "Требования:\n"
        "- Каждый элемент из списка должен получить ровно одно назначение.\n"
        "- Поле id — это id элемента, поле topic — id темы из списка выше.\n"
        "- Перечисли все id элементов без пропусков и повторов; не придумывай "
        "новые id тем.\n"
        "- Если сомневаешься, выбери наиболее близкую по смыслу тему.\n\n"
        + _json_hint('{"assignments": [{"id": "<id элемента>", "topic": "<id темы>"}]}')
    )


def match_pairs_prompt(pairs: Sequence[Mapping[str, Any]]) -> str:
    """Build the prompt deciding whether each pair of nodes is the same topic."""

    pair_ids = [_text(pair.get("pair")) for pair in pairs]
    blocks: list[str] = []
    for pair in pairs:
        pair_id = _text(pair.get("pair"))
        blocks.append(
            f"Пара {pair_id}:\n"
            f"  A: {_text(pair.get('a_title'))}\n"
            f"  Сводка A: {_text(pair.get('a_summary'))}\n"
            f"  B: {_text(pair.get('b_title'))}\n"
            f"  Сводка B: {_text(pair.get('b_summary'))}"
        )
    pairs_block = "\n\n".join(blocks) if blocks else "(пар нет)"
    pair_id_list = ", ".join(pair_ids) if pair_ids else "(нет пар)"

    return (
        "Ты сопоставляешь разделы двух семантических деревьев знаний.\n\n"
        "Для каждой пары узлов A и B реши, обозначают ли они одну и ту же тему "
        "(same: true) или разные темы (same: false). Учитывай заголовки, "
        "сводки и ключевые слова.\n\n"
        f"Пары для сравнения:\n{pairs_block}\n\n"
        f"Все id пар: {pair_id_list}.\n\n"
        "Требования:\n"
        "- Дай решение ровно для каждой пары id из списка, без пропусков и "
        "повторов.\n"
        "- Поле pair — id пары, поле same — булево true или false.\n"
        "- same=true только если темы действительно совпадают по смыслу.\n\n"
        + _json_hint('{"decisions": [{"pair": "<id пары>", "same": true}]}')
    )


def summarize_node_prompt(
    title: str,
    *,
    children: Sequence[Mapping[str, Any]] = (),
    samples: Sequence[str] = (),
) -> str:
    """Build the prompt summarizing one node from its children and records."""

    child_lines = [
        f"- {_text(child.get('title'))}: {_text(child.get('summary'))}"
        for child in children
    ]
    sample_lines = [
        f"- {_text(sample)}" for sample in samples if _text(sample)
    ]
    children_block = _bullet_lines(child_lines, "- (дочерних узлов нет)")
    samples_block = _bullet_lines(sample_lines, "- (записей нет)")

    return (
        "Ты пишешь сводку узла семантического дерева знаний на русском языке.\n\n"
        f"Узел: {_text(title)}\n\n"
        f"Дочерние узлы:\n{children_block}\n\n"
        f"Сводки записей узла:\n{samples_block}\n\n"
        "Требования:\n"
        "- summary — 1–2 предложения, что объединяет содержимое узла;\n"
        "- keywords — от 3 до 8 ключевых слов или коротких словосочетаний "
        "для поиска;\n"
        "- не пересказывай отдельные записи, а обобщай тему и назначение узла.\n\n"
        + _json_hint('{"summary": "...", "keywords": ["...", "...", "..."]}')
    )
