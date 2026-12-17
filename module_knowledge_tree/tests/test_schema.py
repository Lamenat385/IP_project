from __future__ import annotations

import hashlib

import pytest

from source.kb.schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEAF_CAP,
    DEFAULT_MAX_DEPTH,
    DEFAULT_UNIT_CHUNK,
    LABELS,
    SCHEMA_VERSION,
    Unit,
    normalize_for_compare,
    normalize_title,
    record_uid,
    title_similarity,
    title_tokens,
)


def test_constants():
    assert LABELS == ("факт", "закон", "умение")
    assert SCHEMA_VERSION == 1
    assert DEFAULT_LEAF_CAP == 20
    assert DEFAULT_MAX_DEPTH == 4
    assert DEFAULT_BATCH_SIZE == 60
    assert DEFAULT_UNIT_CHUNK == 25


def test_normalize_for_compare_casefold_yo_punct_spaces():
    assert normalize_for_compare("  Ёлка,  ПРАВО!  ") == "елка право"
    assert normalize_for_compare("А-Б/В_Г") == "а б в г"
    assert normalize_for_compare("Много   пробелов\nи\tтабов") == "много пробелов и табов"
    assert normalize_for_compare("") == ""


def test_record_uid_matches_contract_formula():
    text = "Ёлка — это дерево!"
    normalized = normalize_for_compare(text)
    expected = hashlib.sha1(
        (normalized + "\x1f" + "факт").encode("utf-8")
    ).hexdigest()
    assert record_uid(text, "факт") == expected
    assert len(expected) == 40


def test_record_uid_label_and_normalization_dependence():
    a = record_uid("Право собственности.", "факт")
    b = record_uid("право   собственности", "факт")
    c = record_uid("Право собственности.", "закон")
    assert a == b
    assert a != c
    assert record_uid("ёлка", "факт") == record_uid("елка", "факт")


def test_normalize_title_strips_numbering_and_punctuation():
    assert normalize_title("§ 3. Право собственности") == "право собственности"
    assert normalize_title("Глава 7: Обязательства") == "обязательства"
    assert normalize_title("  ЁЖИК,  ПРАВО! ") == "ежик право"
    assert normalize_title("§ 3. Глава 7: Тема") == "тема"
    assert normalize_title("") == ""


def test_title_tokens_min_length():
    assert title_tokens("Право собственности на жильё") == {
        "право",
        "собственности",
        "жилье",
    }
    assert title_tokens("Я и он") == set()


def test_title_similarity():
    assert title_similarity("Право собственности", [], "право собственности", []) == 1.0
    sim = title_similarity("Право собственности", ["земля"], "Право аренды", ["земля"])
    assert 0.0 < sim < 1.0
    # tokens: a = {право, собственности, земля}; b = {право, аренды, земля}
    assert sim == pytest.approx(2 / 4)
    assert title_similarity("", [], "", []) == 0.0
    assert title_similarity("Я", [], "Он", []) == 0.0
    assert title_similarity("Право", [], "Закон", []) == 0.0


def test_unit_dataclass():
    unit = Unit(
        unit_id="U000001",
        doc="d.pdf",
        heading="Глава",
        record_uids=("a", "b"),
        samples=("s",),
    )
    assert unit.unit_id == "U000001"
    with pytest.raises(Exception):
        unit.unit_id = "U000002"  # frozen
