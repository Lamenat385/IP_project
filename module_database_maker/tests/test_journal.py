"""Tests for the append-only journal and the atomic state store (CONTRACT 6.4)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from source.journal import Journal, StateStore
from source.schema import Position, Record, dedup_key

SUMMARY = "Признак делимости на три"
TEXT = "Число делится на 3 тогда и только тогда, когда сумма его цифр делится на 3."


def _record(
    summary: str = SUMMARY,
    text: str = TEXT,
    *,
    record_id: str = "E000001",
    block_id: str = "B000001",
) -> Record:
    return Record(
        id=record_id,
        label="факт/закон",
        summary=summary,
        text=text,
        block_id=block_id,
        position=Position(
            doc="algebra_7.md",
            heading_path=("Глава 1", "§ 2"),
            char_start=100,
            char_end=400,
            line_start=10,
            line_end=20,
        ),
        run_id="20261201_120000",
        prompt_version="1",
        created_at="2026-12-01T12:00:00+00:00",
    )


# --------------------------------------------------------------------------- #
# ids / append / load
# --------------------------------------------------------------------------- #


def test_next_id_is_e_format_and_increments(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    assert journal.next_id() == "E000001"
    assert len(journal) == 0

    journal.append(_record(record_id="E000001"))
    assert journal.next_id() == "E000002"

    auto = _record(summary="Другое знание", text="Другой самостоятельный текст записи.", record_id="")
    journal.append(auto)
    assert auto.id == "E000002"
    assert journal.next_id() == "E000003"
    journal.close()


def test_append_writes_one_json_line_per_record(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    journal.append(_record())
    journal.append(_record(summary="Второе знание", text="Отдельный текст второго знания.", record_id="E000002"))
    journal.close()

    raw = path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    lines = raw.splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["id"] == "E000001"
    assert first["label"] == "факт/закон"
    assert first["block_id"] == "B000001"
    assert first["position"]["doc"] == "algebra_7.md"
    assert first["position"]["heading_path"] == ["Глава 1", "§ 2"]
    assert json.loads(lines[1])["id"] == "E000002"


def test_load_indexes_existing_records_and_continues_numbering(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    for index in range(1, 4):
        journal.append(_record(summary=f"Знание {index}", text=f"Текст знания номер {index}.", record_id=f"E{index:06d}"))
    journal.close()

    resumed = Journal(path)
    resumed.load()
    assert len(resumed) == 3
    assert [record.id for record in resumed.records] == ["E000001", "E000002", "E000003"]
    assert resumed.next_id() == "E000004"
    assert resumed.has_duplicate("Знание 2", "Текст знания номер 2.")
    resumed.close()


def test_load_of_missing_file_is_empty(tmp_path: Path):
    journal = Journal(tmp_path / "missing.jsonl")
    journal.load()
    assert len(journal) == 0
    assert journal.records == []
    assert journal.next_id() == "E000001"
    journal.close()


def test_load_skips_blank_and_malformed_lines(tmp_path: Path, caplog):
    path = tmp_path / "journal.jsonl"
    good_one = json.dumps(_record(record_id="E000001").as_dict(), ensure_ascii=False)
    good_two = json.dumps(
        _record(summary="Второе", text="Второй текст записи журнала.", record_id="E000002").as_dict(),
        ensure_ascii=False,
    )
    path.write_text(
        good_one + "\n"
        "\n"
        "это не json\n"
        + good_two + "\n"
        '{"id": "E000003", "label": "факт/закон", "summary": "обрыв',
        encoding="utf-8",
    )

    journal = Journal(path)
    with caplog.at_level(logging.WARNING, logger="dbmaker"):
        journal.load()
    journal.close()

    assert [record.id for record in journal.records] == ["E000001", "E000002"]
    # The skipped tail announced E000003, so that id must not be reused.
    assert journal.next_id() == "E000004"
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "skipping malformed line" in messages


def test_truncated_trailing_line_is_tolerated_and_append_recovers(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    journal.append(_record())
    journal.close()

    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"id": "E000099", "label": "факт/закон"')  # no trailing newline

    reloaded = Journal(path)
    reloaded.load()
    assert [record.id for record in reloaded.records] == ["E000001"]
    # The truncated tail already announced E000099: keep ids monotonic.
    assert reloaded.next_id() == "E000100"

    fresh = _record(summary="После падения", text="Запись, добавленная после обрыва файла.", record_id="")
    reloaded.append(fresh)
    reloaded.close()

    assert fresh.id == "E000100"
    assert path.read_text(encoding="utf-8").endswith("\n")

    third = Journal(path)
    third.load()
    assert [record.id for record in third.records] == ["E000001", "E000100"]
    third.close()


def test_load_skips_invalid_utf8_lines(tmp_path: Path, caplog):
    path = tmp_path / "journal.jsonl"
    good_one = json.dumps(_record(record_id="E000001").as_dict(), ensure_ascii=False).encode("utf-8")
    good_two = json.dumps(
        _record(summary="Второе", text="Второй текст записи журнала.", record_id="E000002").as_dict(),
        ensure_ascii=False,
    ).encode("utf-8")
    path.write_bytes(good_one + b"\n" + b'\xff\xfe{"broken": true}\n' + good_two + b"\n")

    journal = Journal(path)
    with caplog.at_level(logging.WARNING, logger="dbmaker"):
        journal.load()
    journal.close()

    assert [record.id for record in journal.records] == ["E000001", "E000002"]
    assert journal.next_id() == "E000003"
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "line 2" in messages
    assert "UTF-8" in messages
    # No replacement characters leak into the surviving records.
    assert all("\ufffd" not in record.text for record in journal.records)


def test_next_id_skips_the_id_of_a_skipped_tail(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    journal.append(_record(record_id="E000001"))
    journal.close()

    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"id": "E000007", "label": "факт/закон"')

    reloaded = Journal(path)
    reloaded.load()
    assert [record.id for record in reloaded.records] == ["E000001"]
    assert reloaded.next_id() == "E000008"
    reloaded.close()


def test_append_after_invalid_utf8_tail_keeps_the_file_loadable(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    good = json.dumps(_record(record_id="E000001").as_dict(), ensure_ascii=False).encode("utf-8")
    # Second line: a half-written UTF-8 sequence without a trailing newline.
    path.write_bytes(good + b"\n" + b'{"id": "E000002", "text": "\xd0')

    journal = Journal(path)
    journal.load()
    fresh = _record(
        summary="После обрыва", text="Другая запись после повреждённого хвоста.", record_id=""
    )
    journal.append(fresh)
    journal.close()

    assert fresh.id == "E000003"
    assert path.read_bytes().endswith(b"\n")

    reloaded = Journal(path)
    reloaded.load()
    reloaded.close()
    assert [record.id for record in reloaded.records] == ["E000001", "E000003"]


# --------------------------------------------------------------------------- #
# duplicate detection
# --------------------------------------------------------------------------- #


def test_dedup_key_normalizes_whitespace_case_and_punctuation():
    assert dedup_key("Признак  делимости", "Число делится на 3!") == dedup_key(
        "признак делимости", "число делится на 3"
    )
    assert dedup_key("Ёлка", "Текст") == dedup_key("елка", "текст")
    assert dedup_key("Одно", "текст") != dedup_key("Другое", "текст")
    assert dedup_key("Одно", "текст") != dedup_key("Одно", "другой текст")


def test_has_duplicate_uses_summary_and_text_together(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_record(summary="Признак делимости", text="Число делится на 3."))

    assert journal.has_duplicate("Признак делимости", "Число делится на 3.")
    assert journal.has_duplicate("ПРИЗНАК  ДЕЛИМОСТИ!", "число делится на 3")
    assert not journal.has_duplicate("Признак делимости", "Совсем другой текст.")
    assert not journal.has_duplicate("Другое описание", "Число делится на 3.")
    journal.close()


def test_duplicate_record_id_logs_a_warning(tmp_path: Path, caplog):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_record(record_id="E000007"))

    with caplog.at_level(logging.WARNING, logger="dbmaker"):
        journal.append(
            _record(
                summary="Совсем другое знание",
                text="Совсем другой текст записи для проверки предупреждения.",
                record_id="E000007",
            )
        )
    journal.close()

    assert len(journal.records) == 2
    assert journal.next_id() == "E000008"
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "duplicate record id E000007" in messages


# --------------------------------------------------------------------------- #
# snapshots
# --------------------------------------------------------------------------- #


def test_snapshot_json_writes_array_and_returns_count(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_record())
    journal.append(_record(summary="Второе", text="Второй текст записи.", record_id="E000002"))
    target = tmp_path / "readable" / "journal.json"

    count = journal.snapshot_json(target)
    journal.close()

    assert count == 2
    raw = target.read_text(encoding="utf-8")
    assert "факт/закон" in raw  # ensure_ascii=False
    payload = json.loads(raw)
    assert isinstance(payload, list)
    assert [entry["id"] for entry in payload] == ["E000001", "E000002"]
    assert payload[0]["position"]["doc"] == "algebra_7.md"
    assert [path.name for path in target.parent.iterdir()] == ["journal.json"]


def test_snapshot_json_of_empty_journal_is_empty_array(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    target = tmp_path / "journal.json"
    assert journal.snapshot_json(target) == 0
    journal.close()
    assert json.loads(target.read_text(encoding="utf-8")) == []


# --------------------------------------------------------------------------- #
# StateStore
# --------------------------------------------------------------------------- #


def test_state_store_round_trip(tmp_path: Path):
    target = tmp_path / "nested" / "state.json"
    state = {
        "version": 1,
        "run_id": "20261201_120000",
        "model": "qwen3.5:4b",
        "prompt_version": "1",
        "input_sha256": "a" * 64,
        "blocks_sha256": "b" * 64,
        "options": {"target_tokens": 1000, "window": 2, "chars_per_token": 3.3},
        "last_block_id": "B000042",
        "next_index": 43,
        "processed": 42,
        "records": 57,
        "failed_blocks": ["B000010"],
        "finished": False,
        "started_at": "2026-12-01T12:00:00+00:00",
        "updated_at": "2026-12-01T12:04:11+00:00",
    }

    StateStore.save(target, state)
    assert StateStore.load(target) == state
    assert json.loads(target.read_text(encoding="utf-8")) == state
    assert target.read_text(encoding="utf-8").endswith("\n")
    assert [path.name for path in target.parent.iterdir()] == ["state.json"]


def test_state_store_load_missing_returns_none(tmp_path: Path):
    assert StateStore.load(tmp_path / "nope.json") is None


def test_state_store_load_broken_returns_none(tmp_path: Path, caplog):
    broken = tmp_path / "state.json"
    broken.write_text("не json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="dbmaker"):
        assert StateStore.load(broken) is None
    assert caplog.records


def test_state_store_load_non_object_returns_none(tmp_path: Path):
    target = tmp_path / "state.json"
    target.write_text("[1, 2, 3]", encoding="utf-8")
    assert StateStore.load(target) is None


def test_journal_context_manager_closes_file(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    with Journal(path) as journal:
        journal.append(_record())
        assert journal._handle is not None  # noqa: SLF001 - lifecycle assertion
    assert journal._handle is None  # noqa: SLF001
    reloaded = Journal(path)
    reloaded.load()
    assert len(reloaded) == 1
    reloaded.close()