"""Tests for search prompts and JSON schemas."""

from __future__ import annotations

from source.tools.prompts import (
    RECORD_SYSTEM_PROMPT,
    SEARCH_PROMPT_VERSION,
    SELECT_SCHEMA,
    TOPIC_SYSTEM_PROMPT,
    record_select_prompt,
    topic_select_prompt,
)


def test_prompt_version_and_schema():
    assert isinstance(SEARCH_PROMPT_VERSION, str) and SEARCH_PROMPT_VERSION
    assert SELECT_SCHEMA["type"] == "object"
    assert SELECT_SCHEMA["additionalProperties"] is False
    assert SELECT_SCHEMA["required"] == ["selected"]
    items = SELECT_SCHEMA["properties"]["selected"]
    assert items["type"] == "array"
    assert items["items"]["type"] == "string"
    assert "selected" in TOPIC_SYSTEM_PROMPT
    assert "selected" in RECORD_SYSTEM_PROMPT
    assert "JSON" in TOPIC_SYSTEM_PROMPT and "JSON" in RECORD_SYSTEM_PROMPT


def test_topic_select_prompt_lists_query_and_all_candidates():
    prompt = topic_select_prompt(
        "как умножать матрицы",
        node_title="Корпус",
        node_summary="Корень дерева",
        candidates=[
            {
                "id": "C1",
                "title": "Матрицы и операции",
                "summary": "Определения и умножение",
                "keywords": ["матрица", "умножение"],
                "records": 43,
            },
            {
                "id": "C2",
                "title": "Логика",
                "summary": "Кванторы",
                "keywords": [],
                "records": 17,
            },
        ],
        max_select=2,
    )
    assert "как умножать матрицы" in prompt
    assert "Корпус" in prompt
    assert "id: C1" in prompt and "id: C2" in prompt
    assert "Матрицы и операции" in prompt
    assert "матрица, умножение" in prompt
    assert "записей: 43" in prompt
    assert "записей: 17" in prompt
    assert "не более 2" in prompt
    assert '{"selected": ["C1", ...]}' in prompt


def test_record_select_prompt_lists_records_and_clips_text():
    long_text = "слово " * 200
    prompt = record_select_prompt(
        "правила де Моргана",
        node_title="Операции над множествами",
        node_summary="Сводка",
        records=[
            {
                "id": "R1",
                "label": "умение",
                "summary": "Проверка правил",
                "text": long_text,
            },
            {
                "id": "R2",
                "label": "факт",
                "summary": "Определение",
                "text": "Короткий текст",
            },
        ],
        max_select=3,
        max_record_chars=100,
    )
    assert "правила де Моргана" in prompt
    assert "Операции над множествами" in prompt
    assert "id: R1" in prompt and "id: R2" in prompt
    assert "метка: умение" in prompt
    assert "сводка: Проверка правил" in prompt
    assert "Короткий текст" in prompt
    assert "не более 3" in prompt
    assert '{"selected": ["R1", ...]}' in prompt
    assert "слово " * 200 not in prompt
    assert "…" in prompt


def test_prompts_do_not_mix_local_id_namespaces():
    topic_prompt = topic_select_prompt(
        "q", node_title="Корпус", candidates=[
            {"id": "C1", "title": "T", "summary": "", "keywords": [], "records": 1}
        ], max_select=1,
    )
    record_prompt = record_select_prompt(
        "q", node_title="T", records=[
            {"id": "R1", "label": "факт", "summary": "S", "text": "X"}
        ], max_select=1,
    )
    assert "C1" in topic_prompt and "R1" not in topic_prompt
    assert "R1" in record_prompt and "C1" not in record_prompt
