"""Tests for the extraction prompts and the structured-output schema (CONTRACT 6.5)."""

from __future__ import annotations

import json

import pytest

from source.prompts import (
    PROMPT_VERSION,
    RECORDS_SCHEMA,
    SYSTEM_PROMPT,
    build_repair_prompt,
    build_user_prompt,
)
from source.schema import LABELS, ModelRecord


def _window(make_block, count: int = 9):
    return [
        make_block(
            f"B{index:06d}",
            f"Уникальный текст блока {index}: определение, свойство и пример знания.",
            order=index,
            heading_path=("Глава 1", f"§ {index}"),
        )
        for index in range(1, count + 1)
    ]


def _count(prompt: str, needle: str) -> int:
    return prompt.count(needle)


# --------------------------------------------------------------------------- #
# Window rendering
# --------------------------------------------------------------------------- #


def test_prompt_contains_exactly_five_blocks_and_one_central_marker(make_block):
    window = _window(make_block, 5)
    prompt = build_user_prompt(window, "B000003")

    assert _count(prompt, "<<<BLOCK ") == 5
    assert _count(prompt, "| ЦЕНТРАЛЬНЫЙ>>>") == 1
    assert _count(prompt, "| КОНТЕКСТ ДО>>>") == 2
    assert _count(prompt, "| КОНТЕКСТ ПОСЛЕ>>>") == 2
    assert "Центральный блок: B000003" in prompt
    assert "Извлеки знания только из центрального блока B000003" in prompt

    # Blocks are rendered in order around the central one.
    ids = ["B000001", "B000002", "B000003", "B000004", "B000005"]
    positions = [prompt.index(f"<<<BLOCK {block_id} |") for block_id in ids]
    assert positions == sorted(positions)
    assert "<<<BLOCK B000003 | ЦЕНТРАЛЬНЫЙ>>>" in prompt


def test_prompt_renders_seven_blocks_without_clipping(make_block):
    # --window 3 in the pipeline means seven blocks; nothing may be dropped.
    window = _window(make_block, 7)
    prompt = build_user_prompt(window, "B000004")

    assert _count(prompt, "<<<BLOCK ") == 7
    assert _count(prompt, "| ЦЕНТРАЛЬНЫЙ>>>") == 1
    assert _count(prompt, "| КОНТЕКСТ ДО>>>") == 3
    assert _count(prompt, "| КОНТЕКСТ ПОСЛЕ>>>") == 3
    for block in window:
        assert block.text in prompt
    assert prompt.index("<<<BLOCK B000004 | ЦЕНТРАЛЬНЫЙ>>>") < prompt.index(
        "<<<BLOCK B000005 |"
    )
    # The marker sits at the right position: three blocks before it, three
    # after it.
    markers = prompt.split("<<<BLOCK ")[1:]
    assert markers[3].startswith("B000004 | ЦЕНТРАЛЬНЫЙ>>>")


def test_prompt_renders_three_blocks_without_clipping(make_block):
    window = _window(make_block, 3)
    prompt = build_user_prompt(window, "B000002")

    assert _count(prompt, "<<<BLOCK ") == 3
    assert _count(prompt, "| ЦЕНТРАЛЬНЫЙ>>>") == 1
    assert _count(prompt, "| КОНТЕКСТ ДО>>>") == 1
    assert _count(prompt, "| КОНТЕКСТ ПОСЛЕ>>>") == 1
    assert window[0].text in prompt
    assert window[2].text in prompt


def test_prompt_keeps_the_order_it_is_given(make_block):
    window = _window(make_block, 5)
    shuffled = [window[2], window[0], window[4], window[1], window[3]]

    prompt = build_user_prompt(shuffled, "B000003")

    assert _count(prompt, "<<<BLOCK ") == 5
    rendered = [block for block in shuffled if f"<<<BLOCK {block.id} |" in prompt]
    assert [block.id for block in rendered] == [block.id for block in shuffled]
    positions = [prompt.index(f"<<<BLOCK {block.id} |") for block in rendered]
    assert positions == sorted(positions)
    assert prompt.index("<<<BLOCK B000003 | ЦЕНТРАЛЬНЫЙ>>>") < prompt.index(
        "<<<BLOCK B000001 |"
    )


def test_prompt_fewer_blocks_at_document_edges(make_block):
    window = _window(make_block, 5)

    first = build_user_prompt(window[:3], "B000001")
    assert _count(first, "<<<BLOCK ") == 3
    assert _count(first, "| КОНТЕКСТ ДО>>>") == 0
    assert _count(first, "| ЦЕНТРАЛЬНЫЙ>>>") == 1
    assert _count(first, "| КОНТЕКСТ ПОСЛЕ>>>") == 2

    last = build_user_prompt(window, "B000005")
    assert _count(last, "<<<BLOCK ") == 5
    assert _count(last, "| КОНТЕКСТ ДО>>>") == 4
    assert _count(last, "| КОНТЕКСТ ПОСЛЕ>>>") == 0

    single = build_user_prompt(window[2:3], "B000003")
    assert _count(single, "<<<BLOCK ") == 1
    assert _count(single, "| ЦЕНТРАЛЬНЫЙ>>>") == 1


def test_prompt_rejects_empty_window_and_unknown_central_block(make_block):
    window = _window(make_block, 3)
    with pytest.raises(ValueError):
        build_user_prompt([], "B000001")
    with pytest.raises(ValueError):
        build_user_prompt(window, "B999999")


def test_prompt_does_not_leak_journal_or_previous_answers(make_block):
    window = _window(make_block, 5)
    prompt = build_user_prompt(window, "B000003").lower()

    assert "e000001" not in prompt
    assert "journal" not in prompt
    assert "журнал" not in prompt
    assert "предыдущ" not in prompt
    assert "конспект" not in prompt
    assert "оглавлен" not in prompt
    assert "прошлый ответ" not in prompt

    # Every rendered block text appears exactly once.
    for block in window[1:4]:
        assert prompt.count(block.text.lower()) == 1


def test_prompt_renders_only_window_text(make_block):
    window = _window(make_block, 9)
    prompt = build_user_prompt(window, "B000005")
    # The entire window is rendered: no silently dropped blocks.
    for block in window:
        assert block.text in prompt
    assert _count(prompt, "<<<BLOCK ") == 9


# --------------------------------------------------------------------------- #
# Repair prompt
# --------------------------------------------------------------------------- #


def test_repair_prompt_keeps_the_window_and_the_rejected_record(make_block):
    window = _window(make_block, 5)
    central = "B000003"
    invalid = ModelRecord(
        label="теорема",
        summary="См. выше",
        text="Коротко",
        block_id="B000009",
    )
    issues = ["E_LABEL: метка недопустима", "E_BLOCK_NOT_CENTRAL: блок не центральный"]

    prompt = build_repair_prompt(window, central, invalid, issues)

    assert build_user_prompt(window, central) in prompt
    payload = json.dumps(invalid.as_dict(), ensure_ascii=False, sort_keys=True)
    assert payload in prompt
    for issue in issues:
        assert f"- {issue}" in prompt
    assert "Предыдущий ответ был отклонён проверкой" in prompt
    assert "ровно одной исправленной записью" in prompt


def test_repair_prompt_without_issue_text_still_renders(make_block):
    window = _window(make_block, 3)
    invalid = ModelRecord(label="умение", summary="Измерять", text="Измерять силу тока.", block_id="B000002")
    prompt = build_repair_prompt(window, "B000002", invalid, [])
    assert "(нет описания ошибки)" in prompt


# --------------------------------------------------------------------------- #
# System prompt and output schema
# --------------------------------------------------------------------------- #


def test_prompt_version_is_a_string_version():
    assert isinstance(PROMPT_VERSION, str)
    assert PROMPT_VERSION == "8"


def test_system_prompt_covers_the_contract_rules():
    lowered = SYSTEM_PROMPT.lower()
    for label in LABELS:
        assert label in lowered
    assert "центральн" in lowered
    assert "block_id" in lowered
    assert "json" in lowered
    assert "пустой массив" in lowered
    assert "атомарн" in lowered or "одна запись" in lowered
    # No journal/previous-record material is part of the system prompt.
    assert "e000" not in lowered
    assert "предыдущие ответы" in lowered  # mentioned as forbidden, not included


def _label_bullet(label: str) -> str:
    """Return the lowercased SYSTEM_PROMPT line that defines ``label``."""
    prefix = f"- «{label}»"
    for line in SYSTEM_PROMPT.splitlines():
        if line.startswith(prefix):
            return line.lower()
    raise AssertionError(f"the «{label}» bullet is missing from SYSTEM_PROMPT")


def test_system_prompt_requires_complete_numeric_facts():
    lowered = SYSTEM_PROMPT.lower()
    # Numeric knowledge is a fact now: both retired labels are gone, quoted or not.
    assert "численный факт" not in lowered
    assert "«численный факт»" not in lowered
    assert "факт/закон" not in lowered
    assert "«факт/закон»" not in lowered
    assert "«факт»" in lowered

    # The `факт` bullet itself must require value + object/quantity + unit +
    # conditions for a number, not just mention "числ" somewhere.
    fact_bullet = _label_bullet("факт")
    assert "числ" in fact_bullet
    assert "значение" in fact_bullet
    assert "объект или величину" in fact_bullet
    assert "единиц" in fact_bullet
    assert "услови" in fact_bullet
    assert "голое число" in lowered


def test_system_prompt_treats_definitions_as_facts():
    """A small local model tagged definitions with «называется» as laws (v5 run).

    The prompt must say that introducing a term stays a fact, even when the
    sentence is phrased as "if …, then it is called …".
    """

    lowered = SYSTEM_PROMPT.lower()
    fact_bullet = _label_bullet("факт")
    law_bullet = _label_bullet("закон")
    assert "называется" in fact_bullet
    assert "всегда «факт»" in fact_bullet
    assert "определение, которое вводит термин, законом не является" in law_bullet
    assert "если …, то объект называется" in lowered
    assert "определение, а не закон" in lowered


def test_system_prompt_requires_complete_skills():
    lowered = SYSTEM_PROMPT.lower()
    assert "умение" in lowered
    # An action plus its object and conditions, not a bare verb.
    assert "объект" in lowered
    assert "услови" in lowered or "критери" in lowered
    assert "голый глагол" in lowered
    assert "амперметр" in lowered
    # Exercises/tasks are actionable skills, not discarded as "theory-free".
    assert "упражнения без теории" not in lowered
    assert "обязательно извлеки соответствующее умение" in lowered
    assert "не пропускай умение" in lowered
    assert "не возвращай пустой массив, если в блоке есть задание" in lowered
    assert "законченные определения" in lowered


def test_system_prompt_keeps_conditions_and_exceptions_for_rules():
    lowered = SYSTEM_PROMPT.lower()
    assert "закон" in lowered
    assert "условие и следствие" in lowered
    assert "исключен" in lowered or "ограничен" in lowered


def test_system_prompt_separates_fact_and_law():
    lowered = SYSTEM_PROMPT.lower()
    # The combined TASK label was split into `факт` + `закон` (in v4) and the
    # retired `численный факт` label was merged into `факт` (v5, CONTRACT §1).
    # So: definitions/properties are facts, rules/regularities/formulas laws.
    assert "«факт»" in lowered
    assert "«закон»" in lowered
    assert "«факт/закон»" not in lowered
    assert "определение, утверждение, свойство" in lowered
    assert "правило, закономерность" in lowered
    assert "трёх строк" in lowered


def test_system_prompt_defaults_to_fact_when_in_doubt():
    """A small model over-assigns ``закон`` to any weighty-sounding sentence.

    The documented tie-break is therefore "condition + consequence in the
    record, otherwise ``факт``", plus an explicit default to ``факт``.
    """

    lowered = SYSTEM_PROMPT.lower()
    assert "проверка метки" in lowered
    assert "условие и следствие" in lowered
    assert "сомневаешься между «факт» и «закон» — выбирай «факт»" in lowered


def test_records_schema_matches_labels_and_contract():
    assert json.dumps(RECORDS_SCHEMA)  # plain JSON-serializable structure

    records = RECORDS_SCHEMA["properties"]["records"]
    assert records["type"] == "array"
    item = records["items"]
    assert item["type"] == "object"
    assert item["required"] == ["label", "summary", "text", "block_id"]
    assert item["properties"]["label"]["enum"] == list(LABELS)
    assert item["properties"]["label"]["type"] == "string"
    assert item["properties"]["summary"]["type"] == "string"
    assert item["properties"]["text"]["type"] == "string"
    assert item["properties"]["block_id"]["type"] == "string"
    assert RECORDS_SCHEMA["required"] == ["records"]
    assert set(RECORDS_SCHEMA) == {"type", "properties", "required"}