"""Offline tests for ``source.kb.prompts`` schemas and Russian prompt builders."""

from __future__ import annotations

import re

import pytest

from source.kb import prompts
from source.kb.prompts import (
    ASSIGN_SCHEMA,
    KB_PROMPT_VERSION,
    MATCH_SCHEMA,
    SUMMARY_SCHEMA,
    TOPICS_SCHEMA,
    assign_prompt,
    match_pairs_prompt,
    propose_topics_prompt,
    summarize_node_prompt,
)

CYRILLIC = re.compile("[А-Яа-яЁё]")


def _assert_strict_schema(node: object) -> None:
    """Every object schema must forbid extra keys and require all properties."""

    if isinstance(node, list):
        for item in node:
            _assert_strict_schema(item)
        return
    if not isinstance(node, dict):
        return
    schema_type = node.get("type")
    if schema_type == "object":
        assert node.get("additionalProperties") is False, node
        properties = node.get("properties")
        required = node.get("required")
        assert isinstance(properties, dict) and properties, node
        assert isinstance(required, list), node
        assert set(required) == set(properties.keys()), node
        _assert_strict_schema(list(properties.values()))
    elif schema_type == "array":
        assert "items" in node, node
        if "minItems" in node:
            assert node["minItems"] >= 1
        if "minItems" in node and "maxItems" in node:
            assert node["minItems"] <= node["maxItems"]
        _assert_strict_schema(node["items"])
    elif schema_type == "string":
        assert node.get("minLength", 1) >= 1
    elif schema_type == "boolean":
        pass
    else:
        raise AssertionError(f"unexpected schema node: {node!r}")


def _assert_russian_json_prompt(text: str) -> None:
    assert isinstance(text, str) and text.strip()
    assert CYRILLIC.search(text)
    assert "json" in text.lower()
    assert "только json" in text.lower()


def test_prompt_version() -> None:
    assert KB_PROMPT_VERSION == "2"


@pytest.mark.parametrize(
    "schema",
    [TOPICS_SCHEMA, ASSIGN_SCHEMA, MATCH_SCHEMA, SUMMARY_SCHEMA],
)
def test_schemas_are_strict(schema: dict) -> None:
    assert schema["type"] == "object"
    _assert_strict_schema(schema)


def test_schema_top_level_names_match_builders() -> None:
    assert list(TOPICS_SCHEMA["properties"]) == ["topics"]
    assert list(ASSIGN_SCHEMA["properties"]) == ["assignments"]
    assert list(MATCH_SCHEMA["properties"]) == ["decisions"]
    assert list(SUMMARY_SCHEMA["properties"]) == ["summary", "keywords"]

    topics = TOPICS_SCHEMA["properties"]["topics"]["items"]
    assert set(topics["properties"]) == {"title", "summary", "keywords"}
    assert topics["properties"]["keywords"]["minItems"] == 3
    assert topics["properties"]["keywords"]["maxItems"] == 8

    assignment = ASSIGN_SCHEMA["properties"]["assignments"]["items"]
    assert set(assignment["properties"]) == {"id", "topic"}
    assert assignment["properties"]["id"]["type"] == "string"
    assert assignment["properties"]["topic"]["type"] == "string"

    decision = MATCH_SCHEMA["properties"]["decisions"]["items"]
    assert set(decision["properties"]) == {"pair", "same"}
    assert decision["properties"]["same"]["type"] == "boolean"

    assert SUMMARY_SCHEMA["properties"]["summary"]["type"] == "string"
    keywords = SUMMARY_SCHEMA["properties"]["keywords"]
    assert keywords["type"] == "array"
    assert keywords["minItems"] == 3
    assert keywords["maxItems"] == 8
    assert keywords["items"]["type"] == "string"


def test_propose_topics_prompt_contains_samples_limits_and_context() -> None:
    samples = [
        "Первая сводка про законы Ньютона",
        "Вторая сводка про интегралы",
        "Третья сводка про историю Рима",
    ]
    text = propose_topics_prompt(
        samples, min_topics=5, max_topics=15, context="Верхний уровень корпуса"
    )
    _assert_russian_json_prompt(text)
    for sample in samples:
        assert sample in text
    assert "5" in text and "15" in text
    assert "Верхний уровень корпуса" in text
    assert "без нумерации" in text.lower()
    assert "1–2 предложения" in text
    assert "3 до 8" in text
    assert '"topics"' in text


def test_propose_topics_prompt_default_context_and_nested_context() -> None:
    default_text = propose_topics_prompt(["a"], min_topics=2, max_topics=8)
    _assert_russian_json_prompt(default_text)
    assert "верхний уровень корпуса" in default_text.lower()
    assert "a" in default_text

    nested = propose_topics_prompt(
        ["b"], min_topics=2, max_topics=8, context="Подтемы внутри раздела «Алгебра»"
    )
    assert "Подтемы внутри раздела «Алгебра»" in nested


def test_propose_topics_prompt_handles_empty_samples() -> None:
    text = propose_topics_prompt([], min_topics=2, max_topics=8)
    _assert_russian_json_prompt(text)
    assert "2" in text and "8" in text


def test_assign_prompt_lists_every_topic_and_item() -> None:
    topics = [
        {"id": "T1", "title": "Механика", "summary": "Законы движения тел."},
        {"id": "T2", "title": "Алгебра", "summary": "Уравнения и функции."},
        {"id": "T3", "title": "История", "summary": "События прошлого."},
    ]
    items = [
        {"id": "U000001", "text": "Ньютон | законы движения"},
        {"id": "U000002", "text": "Квадратные уравнения"},
        {"id": "U000003", "text": "Римская империя"},
    ]
    text = assign_prompt(topics, items)
    _assert_russian_json_prompt(text)
    for topic in topics:
        assert topic["id"] in text
        assert topic["title"] in text
        assert topic["summary"] in text
    for item in items:
        assert item["id"] in text
        assert item["text"] in text
    assert "ровно одно" in text.lower()
    assert "все id тем" in text.lower()
    assert "все id элементов" in text.lower()
    assert '"assignments"' in text
    assert '"id"' in text and '"topic"' in text


def test_match_pairs_prompt_lists_every_pair_and_field() -> None:
    pairs = [
        {
            "pair": "P1",
            "a_title": "Механика",
            "a_summary": "Движение тел.",
            "b_title": "Кинематика",
            "b_summary": "Описание движения.",
        },
        {
            "pair": "P2",
            "a_title": "Алгебра",
            "a_summary": "Уравнения.",
            "b_title": "История",
            "b_summary": "Прошлое.",
        },
    ]
    text = match_pairs_prompt(pairs)
    _assert_russian_json_prompt(text)
    for pair in pairs:
        for value in pair.values():
            assert value in text
    assert "P1" in text and "P2" in text
    assert "same" in text and "true" in text and "false" in text
    assert '"decisions"' in text


def test_summarize_node_prompt_contains_title_children_and_samples() -> None:
    children = [
        {"title": "Кинематика", "summary": "Описание движения."},
        {"title": "Динамика", "summary": "Силы и масса."},
    ]
    samples = ["Сводка записи один", "Сводка записи два"]
    text = summarize_node_prompt("Механика", children=children, samples=samples)
    _assert_russian_json_prompt(text)
    assert "Механика" in text
    for child in children:
        assert child["title"] in text
        assert child["summary"] in text
    for sample in samples:
        assert sample in text
    assert '"summary"' in text
    assert '"keywords"' in text
    assert "3 до 8" in text


def test_summarize_node_prompt_handles_empty_children_and_samples() -> None:
    text = summarize_node_prompt("Корпус")
    _assert_russian_json_prompt(text)
    assert "Корпус" in text
    assert "нет" in text.lower()


def test_all_schemas_are_plain_json_serializable() -> None:
    import json

    for schema in (TOPICS_SCHEMA, ASSIGN_SCHEMA, MATCH_SCHEMA, SUMMARY_SCHEMA):
        dumped = json.dumps(schema, ensure_ascii=False)
        assert json.loads(dumped) == schema


def test_prompt_module_exposes_expected_names() -> None:
    for name in (
        "KB_PROMPT_VERSION",
        "TOPICS_SCHEMA",
        "ASSIGN_SCHEMA",
        "MATCH_SCHEMA",
        "SUMMARY_SCHEMA",
        "propose_topics_prompt",
        "assign_prompt",
        "match_pairs_prompt",
        "summarize_node_prompt",
    ):
        assert hasattr(prompts, name)
