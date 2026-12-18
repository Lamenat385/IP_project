from __future__ import annotations

import hashlib
import json

import pytest

from source.kb.importer import ImportResult, file_sha256, import_journal
from source.kb.schema import record_uid
from source.kb.store import Store


@pytest.fixture
def store(tmp_path):
    with Store.create(tmp_path / "kb.sqlite") as db:
        yield db


def make_line(
    source_id: str = "E000001",
    text: str = "Текст записи",
    label: str = "факт",
    summary: str = "Сводка",
    **extra,
) -> str:
    obj = {"id": source_id, "label": label, "summary": summary, "text": text}
    obj.update(extra)
    return json.dumps(obj, ensure_ascii=False)


def write_journal(path, lines) -> str:
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_file_sha256(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == hashlib.sha256(b"abc").hexdigest()
    assert file_sha256(str(path)) == hashlib.sha256(b"abc").hexdigest()


def test_import_basic_and_occurrence_mapping(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    line1 = make_line(
        "E000001",
        "Ёлка растёт в лесу",
        "факт",
        "Сводка 1",
        block_id="b1",
        run_id="run-1",
        prompt_version="1",
        created_at="2026-01-01T00:00:00Z",
        position={
            "doc": "doc.pdf",
            "heading_path": ["Глава 1", "Раздел 2"],
            "char_start": 10,
            "char_end": 20,
            "line_start": 2,
            "line_end": 3,
        },
    )
    line2 = make_line("E000002", "Закон о лесе", "закон", "Сводка 2")
    write_journal(path, [line1, "", line2])

    result = import_journal(store, path)
    assert isinstance(result, ImportResult)
    assert result.skipped is False
    assert result.path == str(path)
    assert result.sha256 == file_sha256(path)
    assert result.records_total == 2
    assert result.records_new == 2
    assert result.records_dup == 0

    journal = store.journal(result.journal_id)
    assert journal["status"] == "done"
    assert journal["records_total"] == 2
    assert journal["records_new"] == 2
    assert journal["records_dup"] == 0
    assert journal["path"] == str(path)

    uid1 = record_uid("Ёлка растёт в лесу", "факт")
    rec = store.record(uid1)
    assert rec["label"] == "факт"
    assert rec["summary"] == "Сводка 1"
    assert rec["text"] == "Ёлка растёт в лесу"

    occs = store.occurrences(uid1)
    assert len(occs) == 1
    occ = occs[0]
    assert occ["journal_id"] == result.journal_id
    assert occ["source_id"] == "E000001"
    assert occ["uid"] == uid1
    assert occ["block_id"] == "b1"
    assert occ["doc"] == "doc.pdf"
    assert occ["heading_path"] == ["Глава 1", "Раздел 2"]
    assert (occ["char_start"], occ["char_end"]) == (10, 20)
    assert (occ["line_start"], occ["line_end"]) == (2, 3)
    assert occ["run_id"] == "run-1"
    assert occ["prompt_version"] == "1"
    assert occ["created_at"] == "2026-01-01T00:00:00Z"

    # Defaults for the second record (no optional fields, no position).
    uid2 = record_uid("Закон о лесе", "закон")
    occ2 = store.occurrences(uid2)[0]
    assert occ2["block_id"] == ""
    assert occ2["doc"] == ""
    assert occ2["heading_path"] == []
    assert occ2["char_start"] == occ2["char_end"] == 0
    assert occ2["line_start"] == occ2["line_end"] == 0
    assert occ2["run_id"] == ""
    assert occ2["prompt_version"] == ""
    assert occ2["created_at"] == ""


def test_import_partial_position_defaults(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(
        path,
        [
            make_line(
                "E1",
                "Текст один",
                position={"doc": "d.pdf", "heading_path": ["H"]},
            ),
            make_line(
                "E2",
                "Текст два",
                position={"char_start": 5},
            ),
        ],
    )
    result = import_journal(store, path)
    assert result.records_total == 2
    occ1 = store.occurrences(record_uid("Текст один", "факт"))[0]
    assert occ1["doc"] == "d.pdf"
    assert occ1["heading_path"] == ["H"]
    assert occ1["char_start"] == 0
    occ2 = store.occurrences(record_uid("Текст два", "факт"))[0]
    assert occ2["doc"] == ""
    assert occ2["heading_path"] == []
    assert occ2["char_start"] == 5
    assert occ2["char_end"] == 0


def test_import_progress_batches(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    lines = [make_line(f"E{i:06d}", f"Текст номер {i}") for i in range(1, 6)]
    write_journal(path, lines)
    seen: list[int] = []
    result = import_journal(store, path, batch_size=2, progress=seen.append)
    assert seen == [2, 4, 5]
    assert result.records_total == 5
    assert result.records_new == 5
    assert len(list(store.iter_occurrences(result.journal_id))) == 5


def test_import_progress_not_called_for_empty_journal(tmp_path, store):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    seen: list[int] = []
    result = import_journal(store, path, progress=seen.append)
    assert seen == []
    assert result.records_total == 0
    assert result.records_new == 0
    assert result.records_dup == 0
    assert store.journal(result.journal_id)["status"] == "done"


def test_import_skips_already_done_journal(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(path, [make_line("E1", "Текст один"), make_line("E2", "Текст два")])
    first = import_journal(store, path)
    occ_before = list(store.iter_occurrences())
    journals_before = store.overview()["journals"]

    second = import_journal(store, path)
    assert second.skipped is True
    assert second.journal_id == first.journal_id
    assert second.sha256 == first.sha256
    assert second.records_total == first.records_total == 2
    assert second.records_new == first.records_new == 2
    assert second.records_dup == first.records_dup == 0
    assert store.overview()["journals"] == journals_before
    assert list(store.iter_occurrences()) == occ_before


def test_import_deduplicates_records_across_journals(tmp_path, store):
    j1 = tmp_path / "j1.jsonl"
    j2 = tmp_path / "j2.jsonl"
    write_journal(
        j1,
        [
            make_line("E1", "Одинаковый текст", "факт", "Первая"),
            make_line("E2", "Уникальный текст", "закон", "Вторая"),
        ],
    )
    write_journal(
        j2,
        [
            make_line("E1", "одинаковый   ТЕКСТ.", "факт", "Другая сводка"),
            make_line("E2", "уникальный ТЕКСТ!", "закон", "Третья"),
        ],
    )
    r1 = import_journal(store, j1)
    assert (r1.records_total, r1.records_new, r1.records_dup) == (2, 2, 0)

    r2 = import_journal(store, j2)
    assert (r2.records_total, r2.records_new, r2.records_dup) == (2, 0, 2)

    # Same text, different label -> distinct canonical record.
    j3 = tmp_path / "j3.jsonl"
    write_journal(j3, [make_line("E1", "Одинаковый текст", "умение")])
    r3 = import_journal(store, j3)
    assert (r3.records_total, r3.records_new, r3.records_dup) == (1, 1, 0)

    uid = record_uid("Одинаковый текст", "факт")
    assert len(store.occurrences(uid)) == 2
    assert store.overview()["records"] == 3
    assert store.overview()["occurrences"] == 5


def test_import_resets_unfinished_journal(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(path, [make_line("E1", "Первый текст"), make_line("E2", "Второй текст")])
    sha = file_sha256(path)

    jid = store.begin_journal(sha, "old-path")
    uid1 = record_uid("Первый текст", "факт")
    # Simulate a crashed import: one record already canonical, stale occurrence.
    store.insert_record_if_new(uid1, "факт", "сводка", "Первый текст")
    store.insert_occurrence(jid, "STALE", uid1)
    ghost_uid = record_uid("Призрак", "факт")
    store.insert_record_if_new(ghost_uid, "факт", "ghost", "Призрак")
    store.insert_occurrence(jid, "E999999", ghost_uid)
    assert store.journal(jid)["status"] == "importing"

    result = import_journal(store, path)
    assert result.skipped is False
    assert result.journal_id == jid
    assert result.records_total == 2
    assert result.records_new == 1  # uid1 already existed in records
    assert result.records_dup == 1
    assert store.journal(jid)["status"] == "done"
    assert store.journal(jid)["path"] == str(path)

    occs = list(store.iter_occurrences(jid))
    assert [(o["source_id"], o["uid"]) for o in occs] == [
        ("E1", uid1),
        ("E2", record_uid("Второй текст", "факт")),
    ]
    assert store.occurrences(ghost_uid) == []


@pytest.mark.parametrize(
    "bad_line, expected_fragment",
    [
        ("{not json", "invalid JSON"),
        ("[1, 2, 3]", "JSON object"),
        (json.dumps({"id": "E1", "label": "факт", "summary": "s"}), "missing required field 'text'"),
        (json.dumps({"id": "E1", "label": "нет", "summary": "s", "text": "t"}), "unknown label"),
        (json.dumps({"label": "факт", "summary": "s", "text": "t"}), "missing required field 'id'"),
        (json.dumps({"id": "E1", "label": "факт", "summary": "s", "text": "t", "position": "x"}), "position must be an object"),
        (
            json.dumps(
                {
                    "id": "E1",
                    "label": "факт",
                    "summary": "s",
                    "text": "t",
                    "position": {"heading_path": "H"},
                }
            ),
            "heading_path must be a list",
        ),
        (
            json.dumps(
                {
                    "id": "E1",
                    "label": "факт",
                    "summary": "s",
                    "text": "t",
                    "position": {"char_start": "abc"},
                }
            ),
            "must be an integer",
        ),
    ],
)
def test_import_line_errors_report_line_number(tmp_path, store, bad_line, expected_fragment):
    path = tmp_path / "journal.jsonl"
    write_journal(path, [make_line("E1", "Хорошая строка"), "", bad_line])
    # batch_size=1 commits the first good line before the bad line fails.
    with pytest.raises(ValueError) as exc_info:
        import_journal(store, path, batch_size=1)
    message = str(exc_info.value)
    assert message.startswith("line 3: "), message
    assert expected_fragment in message
    # The failed import leaves no journal, occurrences, records or FTS rows.
    assert store.journal_by_sha(file_sha256(path)) is None
    overview = store.overview()
    assert overview["records"] == 0
    assert overview["occurrences"] == 0
    assert overview["journals"] == 0
    assert overview["unplaced"] == 0
    assert store.check() == []
    assert store.conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0] == 0


def test_import_failed_import_leaves_no_ghosts_and_retry_starts_clean(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    good = [make_line("E1", "Первый текст"), make_line("E2", "Второй текст")]
    write_journal(path, [*good, "{not json"])
    with pytest.raises(ValueError, match="line 3:"):
        import_journal(store, path, batch_size=1)

    assert store.overview()["records"] == 0
    assert store.overview()["occurrences"] == 0
    assert store.overview()["journals"] == 0
    assert store.overview()["unplaced"] == 0
    assert store.check() == []
    assert store.find_records("первый") == []
    assert store.conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0] == 0

    # Retry a fixed file: it starts completely clean and counts all as new.
    write_journal(path, [*good, make_line("E3", "Третий текст")])
    result = import_journal(store, path, batch_size=1)
    assert result.skipped is False
    assert (result.records_total, result.records_new, result.records_dup) == (3, 3, 0)
    assert store.journal(result.journal_id)["status"] == "done"
    assert store.overview()["records"] == 3
    assert store.overview()["occurrences"] == 3
    assert store.overview()["journals"] == 1
    assert store.check() == []
    assert len(store.find_records("текст")) == 3


def test_import_failure_preserves_records_from_other_journals(tmp_path, store):
    j1 = tmp_path / "j1.jsonl"
    j2 = tmp_path / "j2.jsonl"
    write_journal(
        j1,
        [
            make_line("E1", "Общий текст", "факт", "Из первого"),
            make_line("E2", "Только первый журнал", "закон", "Первый"),
        ],
    )
    first = import_journal(store, j1)
    uid_shared = record_uid("Общий текст", "факт")
    uid_first = record_uid("Только первый журнал", "закон")

    write_journal(
        j2,
        [
            make_line("E1", "Общий текст", "факт", "Из второго"),
            make_line("E2", "Только второй журнал", "умение", "Второй"),
            make_line("E3", "Битая метка", "нет", "Плохая"),
        ],
    )
    with pytest.raises(ValueError, match="line 3:"):
        import_journal(store, j2, batch_size=1)

    # Journal 2 is gone; journal 1 and its records/occurrences/FTS survive.
    assert store.journal_by_sha(file_sha256(j2)) is None
    assert store.journal(first.journal_id) is not None
    assert store.overview()["journals"] == 1
    assert store.overview()["records"] == 2
    assert store.overview()["occurrences"] == 2
    assert store.check() == []
    assert store.record(uid_shared) is not None
    assert store.record(uid_first) is not None
    assert store.record(record_uid("Только второй журнал", "умение")) is None
    assert [o["journal_id"] for o in store.occurrences(uid_shared)] == [
        first.journal_id
    ]
    assert len(store.find_records("общий")) == 1
    assert store.find_records("второй") == []
    assert store.conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0] == 2


def test_import_duplicate_source_id_in_file_rolls_back(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(
        path,
        [
            make_line("E1", "Первая строка"),
            make_line("E1", "Другая строка с тем же id"),
            make_line("E2", "Третья строка"),
        ],
    )
    with pytest.raises(ValueError) as exc_info:
        import_journal(store, path, batch_size=1)
    message = str(exc_info.value)
    assert message.startswith("line 2: "), message
    assert "duplicate id" in message and "E1" in message

    assert store.overview()["records"] == 0
    assert store.overview()["occurrences"] == 0
    assert store.overview()["journals"] == 0
    assert store.check() == []
    assert store.conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0] == 0


def test_import_duplicate_source_id_in_same_batch_rolls_back(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(
        path,
        [make_line("E1", "Строка один"), make_line("E1", "Строка два")],
    )
    with pytest.raises(ValueError, match="duplicate id"):
        import_journal(store, path)
    assert store.overview()["records"] == 0
    assert store.overview()["occurrences"] == 0
    assert store.overview()["journals"] == 0
    assert store.check() == []


def test_import_failure_in_progress_callback_rolls_back(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(
        path,
        [make_line("E1", "Текст один"), make_line("E2", "Текст два")],
    )

    def boom(_: int) -> None:
        raise OSError("disk hiccup")

    with pytest.raises(OSError, match="disk hiccup"):
        import_journal(store, path, batch_size=1, progress=boom)
    assert store.journal_by_sha(file_sha256(path)) is None
    assert store.overview()["records"] == 0
    assert store.overview()["occurrences"] == 0
    assert store.overview()["journals"] == 0
    assert store.check() == []
    assert store.conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0] == 0


def test_import_empty_file_imports_done_journal(tmp_path, store):
    path = tmp_path / "empty.jsonl"
    path.write_text(" \n\t\n", encoding="utf-8")
    result = import_journal(store, path)
    assert result.skipped is False
    assert (result.records_total, result.records_new, result.records_dup) == (0, 0, 0)
    assert store.journal(result.journal_id)["status"] == "done"
    assert store.overview()["journals"] == 1
    assert store.overview()["records"] == 0
    assert store.check() == []


def test_import_rejects_non_positive_batch_size(tmp_path, store):
    path = tmp_path / "journal.jsonl"
    write_journal(path, [make_line()])
    with pytest.raises(ValueError):
        import_journal(store, path, batch_size=0)
