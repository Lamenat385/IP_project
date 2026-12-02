"""Tests for record validation and every ``E_*`` code (CONTRACT 6.7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from source.journal import Journal
from source.schema import LABELS, ModelRecord, Position, Record, normalize_label
from source.validation import (
    E_BLOCK_NOT_CENTRAL,
    E_BLOCK_UNKNOWN,
    E_DUPLICATE,
    E_LABEL,
    E_NOT_GROUNDED,
    E_NUMERIC_NO_VALUE,
    E_SUMMARY_EMPTY,
    E_SUMMARY_REFERENCE,
    E_SUMMARY_TOO_LONG,
    E_TEXT_EMPTY,
    E_TEXT_REFERENCE,
    E_TEXT_SHORT,
    Issue,
    ValidationResult,
    Validator,
    _canonical_number,
    _missing_numbers,
    _number_values,
    normalize_record_label,
)

WINDOW_TEXTS = (
    "Алгебраические дроби — это выражения вида a/b, где числитель и знаменатель "
    "являются многочленами.",
    "Число делится на 3 тогда и только тогда, когда сумма его цифр делится на 3.",
    "Плотность воды при температуре 4 °C равна 1000 кг/м³.",
)

CENTRAL_ID = "B000002"
VALID_TEXT = WINDOW_TEXTS[1]
VALID_SUMMARY = "Признак делимости на три"


@pytest.fixture
def window(make_block):
    return [
        make_block("B000001", WINDOW_TEXTS[0], order=1, heading_path=("Глава 1",)),
        make_block(CENTRAL_ID, WINDOW_TEXTS[1], order=2, heading_path=("Глава 1",)),
        make_block("B000003", WINDOW_TEXTS[2], order=3, heading_path=("Глава 1",)),
    ]


@pytest.fixture
def strict_config(config_factory):
    """Config with the grounding check disabled so single codes stay isolated."""
    return config_factory(verify_grounding=False)


def _record(**overrides: object) -> ModelRecord:
    values: dict[str, object] = {
        "label": "факт",
        "summary": VALID_SUMMARY,
        "text": VALID_TEXT,
        "block_id": CENTRAL_ID,
    }
    values.update(overrides)
    return ModelRecord(**values)  # type: ignore[arg-type]


def _codes(result: ValidationResult) -> list[str]:
    return [issue.code for issue in result.issues]


# --------------------------------------------------------------------------- #
# Baseline
# --------------------------------------------------------------------------- #


def test_valid_record_passes(strict_config, window):
    result = Validator(strict_config, None).validate(_record(), window, CENTRAL_ID)
    assert result.ok
    assert result.issues == []
    assert result.error_text() == ""
    assert result.codes == []


def test_valid_record_passes_with_grounding_enabled(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True), None)
    result = validator.validate(_record(), window, CENTRAL_ID)
    assert result.ok, result.error_text()


# --------------------------------------------------------------------------- #
# Label
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "label", ["теорема", "факты", "", "факт/закон", "факт / закон", "числовой факт"]
)
def test_e_label(strict_config, window, label):
    result = Validator(strict_config, None).validate(_record(label=label), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_LABEL]
    assert "недопустима" in result.error_text()


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("ФАКТ", "факт"),
        ("  Факт.  ", "факт"),
        ("ФАКТ!", "факт"),
        ("  ЗАКОН ", "закон"),
        ("Закон.", "закон"),
        ("  Численный   Факт ", "численный факт"),
        ("УМЕНИЕ", "умение"),
    ],
)
def test_label_normalization_accepts_typographic_noise(
    strict_config, window, label, expected
):
    assert normalize_label(label) == expected
    result = Validator(strict_config, None).validate(_record(label=label), window, CENTRAL_ID)
    assert result.ok, result.error_text()
    assert normalize_record_label(_record(label=label)) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("численный факт", "численный факт"),
        ("  Численный   Факт ", "численный факт"),
        ("УМЕНИЕ", "умение"),
        ("умение.", "умение"),
        ("  умение . ", "умение"),
        ("закон", "закон"),
        ("факт", "факт"),
        ("факт/закон", None),
        ("факт / закон", None),
        ("численный-факт", None),
        ("", None),
        ("   ", None),
    ],
)
def test_normalize_label_cases(raw, expected):
    assert normalize_label(raw) == expected


def test_normalize_label_keeps_only_the_four_canonical_labels():
    assert LABELS == ("численный факт", "факт", "закон", "умение")
    for label in LABELS:
        assert normalize_label(label.upper()) == label
    assert len(LABELS) == 4


# --------------------------------------------------------------------------- #
# Summary codes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("summary", ["", "   ", "\n\t "])
def test_e_summary_empty(strict_config, window, summary):
    result = Validator(strict_config, None).validate(_record(summary=summary), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_SUMMARY_EMPTY]


def test_e_summary_too_long(config_factory, window):
    validator = Validator(config_factory(verify_grounding=False, max_summary_chars=10), None)
    result = validator.validate(_record(summary="Очень длинное описание правила"), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_SUMMARY_TOO_LONG]
    assert "10" in result.error_text()


def test_summary_at_the_limit_is_accepted(config_factory, window):
    validator = Validator(config_factory(verify_grounding=False, max_summary_chars=10), None)
    result = validator.validate(_record(summary="Ровно 10!!"), window, CENTRAL_ID)
    assert result.ok, result.error_text()


@pytest.mark.parametrize(
    "summary",
    [
        "См. выше",
        "Смотри там же",
        "Как указано выше",
        "Этот признак разобран ранее",
        "Предыдущий пункт",
    ],
)
def test_e_summary_reference(strict_config, window, summary):
    result = Validator(strict_config, None).validate(_record(summary=summary), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_SUMMARY_REFERENCE]


# --------------------------------------------------------------------------- #
# Text codes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_e_text_empty(strict_config, window, text):
    result = Validator(strict_config, None).validate(_record(text=text), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_TEXT_EMPTY]


def test_e_text_short(strict_config, window):
    result = Validator(strict_config, None).validate(_record(text="Коротко."), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_TEXT_SHORT]


def test_text_at_minimum_length_is_accepted(config_factory, window):
    validator = Validator(config_factory(verify_grounding=False, min_text_chars=10), None)
    result = validator.validate(_record(text="Ровно десять"), window, CENTRAL_ID)
    assert result.ok, result.error_text()


@pytest.mark.parametrize(
    "text",
    [
        "Как сказано выше, число делится на три тогда и только тогда, когда сумма цифр делится на три.",
        "См. рисунок 3: число делится на три, если сумма его цифр делится на три.",
        "Это правило следует из предыдущего пункта и потому всегда выполняется в примерах.",
        "Там же сказано, что число делится на три, когда сумма цифр делится на три.",
        "Смотри пример 2, где число делится на три.",
    ],
)
def test_e_text_reference(strict_config, window, text):
    result = Validator(strict_config, None).validate(_record(text=text), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_TEXT_REFERENCE]


def test_bare_comparison_above_is_not_a_reference(strict_config, window):
    text = "Температура выше 100 °C означает, что вода находится в газообразном состоянии."
    result = Validator(strict_config, None).validate(_record(text=text), window, CENTRAL_ID)
    assert E_TEXT_REFERENCE not in _codes(result)


# --------------------------------------------------------------------------- #
# Block codes
# --------------------------------------------------------------------------- #


def test_e_block_unknown(strict_config, window):
    result = Validator(strict_config, None).validate(_record(block_id="B999999"), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_BLOCK_UNKNOWN]


def test_e_block_not_central(strict_config, window):
    result = Validator(strict_config, None).validate(_record(block_id="B000001"), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_BLOCK_NOT_CENTRAL]


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #


def _journal_record(**overrides: object) -> Record:
    values: dict[str, object] = {
        "id": "E000001",
        "label": "факт",
        "summary": VALID_SUMMARY,
        "text": VALID_TEXT,
        "block_id": CENTRAL_ID,
        "position": Position(doc="algebra_7.md", char_start=0, char_end=10),
    }
    values.update(overrides)
    return Record(**values)  # type: ignore[arg-type]


def test_e_duplicate_against_a_real_journal(tmp_path: Path, strict_config, window):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_journal_record())
    try:
        result = Validator(strict_config, journal).validate(_record(), window, CENTRAL_ID)
    finally:
        journal.close()

    assert not result.ok
    assert _codes(result) == [E_DUPLICATE]


def test_e_duplicate_uses_normalized_fields(tmp_path: Path, strict_config, window):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_journal_record())
    try:
        duplicate = _record(
            summary="ПРИЗНАК  ДЕЛИМОСТИ НА ТРИ!",
            text="ЧИСЛО ДЕЛИТСЯ НА 3 ТОГДА И ТОЛЬКО ТОГДА, КОГДА СУММА ЕГО ЦИФР ДЕЛИТСЯ НА 3",
        )
        result = Validator(strict_config, journal).validate(duplicate, window, CENTRAL_ID)
    finally:
        journal.close()

    assert _codes(result) == [E_DUPLICATE]


def test_no_duplicate_when_text_differs(tmp_path: Path, strict_config, window):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_journal_record())
    try:
        result = Validator(strict_config, journal).validate(
            _record(text="Другой самостоятельный текст про делимость чисел на три."),
            window,
            CENTRAL_ID,
        )
    finally:
        journal.close()
    assert E_DUPLICATE not in _codes(result)


# --------------------------------------------------------------------------- #
# Numbers and grounding
# --------------------------------------------------------------------------- #


def test_e_numeric_no_value(strict_config, window):
    record = _record(
        label="численный факт",
        summary="Зависимость плотности от условий",
        text="Плотность вещества зависит от его температуры и давления окружающей среды.",
    )
    result = Validator(strict_config, None).validate(record, window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_NUMERIC_NO_VALUE]


def test_numeric_fact_with_digits_is_accepted(strict_config, window):
    record = _record(
        label="численный факт",
        summary="Плотность воды",
        text=WINDOW_TEXTS[2],
    )
    result = Validator(strict_config, None).validate(record, window, CENTRAL_ID)
    assert result.ok, result.error_text()


def test_e_not_grounded_low_similarity(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.3), None)
    record = _record(
        label="факт",
        summary="Космический полёт",
        text="Космический корабль медленно летит к далёкой звезде сквозь холодную пустоту и тишину.",
    )
    result = validator.validate(record, window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_NOT_GROUNDED]
    assert "сходство" in result.error_text()


def test_e_not_grounded_missing_number_is_reported(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.3), None)
    text = "Число 987654321 делится на 3 тогда и только тогда, когда сумма его цифр делится на 3."
    result = validator.validate(_record(text=text), window, CENTRAL_ID)
    assert not result.ok
    assert _codes(result) == [E_NOT_GROUNDED]
    assert "987654321" in result.error_text()


def test_verify_grounding_false_skips_the_check(config_factory, window):
    validator = Validator(config_factory(verify_grounding=False), None)
    record = _record(
        label="факт",
        summary="Космический полёт",
        text="Космический корабль медленно летит к далёкой звезде сквозь холодную пустоту и тишину.",
    )
    result = validator.validate(record, window, CENTRAL_ID)
    assert result.ok, result.error_text()


def test_grounding_min_zero_accepts_any_text(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.0), None)
    record = _record(
        summary="Посторонний текст",
        text="Космический корабль медленно летит к далёкой звезде сквозь холодную пустоту.",
    )
    assert validator.validate(record, window, CENTRAL_ID).ok


# --------------------------------------------------------------------------- #
# Grounding is length-independent containment of the central block
# --------------------------------------------------------------------------- #

#: ~7 000 characters of diverse central-block text, so the old window-norm
#: cosine would give a 120-character verbatim excerpt roughly 0.15-0.2 while
#: containment gives exactly 1.0.
_CENTRAL_NOUNS = (
    "Тело", "Вагон", "Ракета", "Молекула", "Жидкость",
    "Кристалл", "Маятник", "Проводник", "Линза", "Поршень",
)
_CENTRAL_VERBS = (
    "движется", "расширяется", "нагревается", "деформируется", "колеблется",
    "ускоряется", "тормозит", "вращается", "сжимается", "смещается",
)
_CENTRAL_ADVERBS = (
    "равномерно", "постепенно", "заметно", "медленно", "быстро",
    "прямолинейно", "периодически", "непрерывно", "обратимо", "необратимо",
)
_LONG_CENTRAL_TEXT = " ".join(
    f"{_CENTRAL_NOUNS[index % len(_CENTRAL_NOUNS)]} "
    f"{_CENTRAL_VERBS[(index * 3) % len(_CENTRAL_VERBS)]} "
    f"{_CENTRAL_ADVERBS[(index * 7) % len(_CENTRAL_ADVERBS)]} "
    f"относительно соседнего участка цепи номер {index}."
    for index in range(1, 101)
)

#: Unrelated context text without digits (numbers would add a second issue).
_OTHER_TEXT = (
    "Многочленом называется сумма одночленов, а приведённым многочленом — "
    "такой, у которого старший коэффициент равен единице и все подобные "
    "слагаемые уже соединены между собой в окончательной записи выражения. "
) * 3

LONG_CENTRAL_ID = "B000100"
LONG_WINDOW_SIZE = len(_LONG_CENTRAL_TEXT)
VERBATIM_SLICE = _LONG_CENTRAL_TEXT[2000:2120]


def _long_window(make_block):
    return [
        make_block("B000099", _OTHER_TEXT, order=99),
        make_block(LONG_CENTRAL_ID, _LONG_CENTRAL_TEXT, order=100),
        make_block("B000101", _OTHER_TEXT, order=101),
    ]


def test_verbatim_excerpt_of_the_central_block_scores_about_one(
    config_factory, make_block
):
    assert LONG_WINDOW_SIZE > 4000  # the window really is long
    assert len(VERBATIM_SLICE) == 120
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.9), None)
    result = validator.validate(
        _record(text=VERBATIM_SLICE, block_id=LONG_CENTRAL_ID),
        _long_window(make_block),
        LONG_CENTRAL_ID,
    )
    assert result.ok, result.error_text()


def test_record_copied_from_a_context_block_is_rejected(config_factory, make_block):
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.3), None)
    copied = _OTHER_TEXT[10:130]
    result = validator.validate(
        _record(text=copied, block_id=LONG_CENTRAL_ID),
        _long_window(make_block),
        LONG_CENTRAL_ID,
    )
    assert not result.ok
    assert _codes(result) == [E_NOT_GROUNDED]
    assert "сходство" in result.error_text()
    # The numeric score is still part of the issue, for the repair prompt.
    assert any(char.isdigit() for char in result.error_text().split("сходство")[1])


def test_paraphrased_record_still_passes_the_default_threshold(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True), None)
    record = _record(
        text="Сумма цифр числа делится на 3 — тогда и само число делится на 3."
    )
    result = validator.validate(record, window, CENTRAL_ID)
    assert result.ok, result.error_text()


def test_empty_record_never_raises_with_grounding_enabled(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True), None)
    result = validator.validate(_record(text="   "), window, CENTRAL_ID)
    assert isinstance(result, ValidationResult)
    assert _codes(result) == [E_TEXT_EMPTY]


def test_missing_central_block_falls_back_to_the_whole_window(config_factory, window):
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.3), None)
    # central_id is absent from the window: the whole window is the reference.
    result = validator.validate(_record(), window, "B999999")
    assert isinstance(result, ValidationResult)
    assert E_NOT_GROUNDED not in _codes(result)


def test_number_must_come_from_the_central_block(config_factory, make_block):
    central = "Скорость света в вакууме постоянна и не зависит от движения источника."
    neighbour = "Скорость света в вакууме равна 299792458 м/с по результатам измерений."
    window = [
        make_block("B000201", neighbour, order=201),
        make_block("B000202", central, order=202),
    ]
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.3), None)
    record = _record(
        text=central + " Она равна 299792458 м/с.",
        block_id="B000202",
    )
    result = validator.validate(record, window, "B000202")
    assert not result.ok
    assert _codes(result) == [E_NOT_GROUNDED]
    assert "299792458" in result.error_text()


# --------------------------------------------------------------------------- #
# Grouped digits: "10 000", "1 234,5", NBSP and narrow NBSP
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,5", "1.5"),
        ("1.5", "1.5"),
        ("007", "7"),
        ("10000", "10000"),
        ("10 000", "10000"),
        ("10\u00a0000", "10000"),
        ("10\u202f000", "10000"),
        ("1 234,5", "1234.5"),
        ("1\u00a0234.5", "1234.5"),
    ],
)
def test_canonical_number_handles_grouped_digits(raw, expected):
    assert _canonical_number(raw) == expected


def test_number_values_agree_on_grouped_and_plain_forms():
    assert "10000" in _number_values("масса 10 000 кг")
    assert "10000" in _number_values("масса 10\u00a0000 кг")
    assert "1234.5" in _number_values("объём 1 234,5 см³")


@pytest.mark.parametrize(
    ("record_text", "block_text"),
    [
        ("масса равна 10000 кг", "масса равна 10 000 кг"),
        ("масса равна 10 000 кг", "масса равна 10000 кг"),
        ("масса равна 10\u00a0000 кг", "масса равна 10000 кг"),
        ("масса равна 10000 кг", "масса равна 10\u00a0000 кг"),
        ("масса равна 10000 кг", "масса равна 10\u202f000 кг"),
        ("объём равен 1 234,5 см³", "объём равен 1234.5 см³"),
        ("объём равен 1234,5 см³", "объём равен 1 234,5 см³"),
    ],
)
def test_missing_numbers_treats_grouped_digits_as_equal(record_text, block_text):
    assert _missing_numbers(record_text, block_text) == []
    assert _missing_numbers(block_text, record_text) == []


def test_grouped_number_in_record_is_grounded(config_factory, make_block):
    central = "Плотность воды при 4 °C равна 1000 кг/м³."
    window = [make_block("B000301", central, order=301)]
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.0), None)
    record = _record(
        label="численный факт",
        summary="Плотность воды",
        text="Плотность воды при 4 °C равна 1 000 кг/м³.",
        block_id="B000301",
    )
    result = validator.validate(record, window, "B000301")
    assert result.ok, result.error_text()


def test_grouped_number_in_block_is_grounded(config_factory, make_block):
    central = "Масса образца равна 10 000 кг при нормальных условиях."
    window = [make_block("B000302", central, order=302)]
    validator = Validator(config_factory(verify_grounding=True, grounding_min=0.0), None)
    record = _record(
        label="численный факт",
        summary="Масса образца",
        text="Масса образца равна 10000 кг при нормальных условиях.",
        block_id="B000302",
    )
    result = validator.validate(record, window, "B000302")
    assert result.ok, result.error_text()


# --------------------------------------------------------------------------- #
# Formatting helpers and robustness
# --------------------------------------------------------------------------- #


def test_issue_and_result_formatting():
    issue = Issue("E_LABEL", "недопустимая метка")
    assert str(issue) == "E_LABEL: недопустимая метка"

    result = ValidationResult(
        ok=False,
        issues=[Issue("E_LABEL", "первая"), Issue("E_TEXT_EMPTY", "вторая")],
    )
    assert result.codes == ["E_LABEL", "E_TEXT_EMPTY"]
    assert result.error_text() == "E_LABEL: первая\nE_TEXT_EMPTY: вторая"


def test_validator_never_raises_on_garbage_input(strict_config, window, make_block):
    validator = Validator(strict_config, None)
    cases = [
        (None, [], "B000001"),
        (object(), [object()], None),
        (_record(), None, None),
        (ModelRecord(label=1, summary=None, text=[], block_id=object()), None, None),  # type: ignore[arg-type]
        (_record(block_id=""), window, None),
    ]
    for record, blocks, central_id in cases:
        result = validator.validate(record, blocks, central_id)  # type: ignore[arg-type]
        assert isinstance(result, ValidationResult)
        assert isinstance(result.error_text(), str)
        assert not result.ok

    # A completely absent config falls back to the documented defaults.
    fallback = Validator(None, None)  # type: ignore[arg-type]
    result = fallback.validate(_record(), window, CENTRAL_ID)
    assert isinstance(result, ValidationResult)


def test_validator_survives_a_broken_journal(strict_config, window):
    class ExplodingJournal:
        def has_duplicate(self, summary: str, text: str) -> bool:
            raise RuntimeError("журнал сломан")

    result = Validator(strict_config, ExplodingJournal()).validate(_record(), window, CENTRAL_ID)  # type: ignore[arg-type]
    assert result.ok, result.error_text()


def test_internal_failure_is_reported_as_E_INTERNAL(strict_config, window, monkeypatch):
    validator = Validator(strict_config, None)
    expected = "E_INTERNAL"

    def explode(*args, **kwargs):
        raise RuntimeError("непредвиденный сбой валидатора")

    monkeypatch.setattr(validator, "_collect", explode)
    result = validator.validate(_record(), window, CENTRAL_ID)

    assert not result.ok
    assert result.codes == [expected]
    assert "непредвиденный сбой" in result.error_text()