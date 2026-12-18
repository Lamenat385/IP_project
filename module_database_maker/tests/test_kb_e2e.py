"""End-to-end offline check: CLI build -> read -> add -> merge with a fake LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from source.kb import cli
from source.kb.schema import record_uid
from source.kb.store import Store


class FakeKBLLM:
    """Deterministic stand-in for the llama.cpp client.

    * ``topics`` — returns the minimum number of topics requested in the prompt;
    * ``assign`` — round-robin over the offered topics, in prompt order;
    * ``summary`` — a fixed valid summary;
    * ``match`` — never merges ambiguous pairs (exact titles are matched in
      code without asking the model).
    """

    model = "fake-kb"

    def __init__(self) -> None:
        self.calls = 0
        self.ensure_calls = 0

    def ensure_model(self) -> str:
        self.ensure_calls += 1
        return self.model

    def chat_json(self, *, system: str, user: str, schema: dict, name: str = "result"):
        self.calls += 1
        if name == "topics":
            match = re.search(r"от (\d+) до (\d+)", user)
            count = int(match.group(1)) if match else 2
            count = max(1, min(count, 5))
            return {
                "topics": [
                    {
                        "title": f"Тема {index}",
                        "summary": f"Описание темы {index}.",
                        "keywords": ["ключ", "слово", "тема"],
                    }
                    for index in range(1, count + 1)
                ]
            }
        if name == "assign":
            item_ids = re.findall(r"^- id: (.+?) \| text:", user, re.MULTILINE)
            topic_ids = re.findall(r"^- id: (.+?) \| title:", user, re.MULTILINE)
            assert item_ids and topic_ids, user[:200]
            return {
                "assignments": [
                    {"id": item_id, "topic": topic_ids[index % len(topic_ids)]}
                    for index, item_id in enumerate(item_ids)
                ]
            }
        if name == "summary":
            return {"summary": "Сводка узла.", "keywords": ["ключ", "слово", "узел"]}
        if name == "match":
            pairs = re.findall(r"Пара (P\d+):", user)
            return {"decisions": [{"pair": pair, "same": False} for pair in pairs]}
        raise AssertionError(f"unexpected model call: {name}")


def _write_journal(path: Path, rows: list[dict]) -> None:
    lines = []
    for index, row in enumerate(rows, start=1):
        lines.append(
            json.dumps(
                {
                    "id": row.get("id", f"E{index:06d}"),
                    "label": row["label"],
                    "summary": row["summary"],
                    "text": row["text"],
                    "block_id": "B000001",
                    "position": {
                        "doc": row["doc"],
                        "heading_path": ["Глава 1", row["heading"]],
                        "char_start": 0,
                        "char_end": 100,
                        "line_start": 1,
                        "line_end": 2,
                    },
                    "run_id": "run-test",
                    "prompt_version": "6",
                    "created_at": "2026-12-02T00:00:00+00:00",
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rows_a() -> list[dict]:
    rows: list[dict] = []
    labels = ["факт", "закон", "умение"]
    docs = [
        ("alg.md", "Матрицы", "Матрица A имеет размер два на два."),
        ("alg.md", "Определители", "Определитель матрицы равен нулю."),
        ("geom.md", "Векторы", "Вектор задаёт направление в пространстве."),
        ("geom.md", "Плоскости", "Плоскость задаётся уравнением."),
        ("stat.md", "События", "Событие имеет вероятность."),
        ("stat.md", "Выборка", "Выборка состоит из наблюдений."),
    ]
    for index, (doc, heading, sentence) in enumerate(docs, start=1):
        for sub in range(2):
            rows.append(
                {
                    "doc": doc,
                    "heading": heading,
                    "label": labels[(index + sub) % 3],
                    "summary": f"Сводка {index}.{sub}",
                    "text": f"{sentence} Вариант {index}.{sub}. Матрица упомянута.",
                }
            )
    return rows


def _rows_b() -> list[dict]:
    # One exact duplicate (same text+label as A), one same text with another
    # label, two brand-new records.
    a_first = _rows_a()[0]
    return [
        {
            "doc": "new.md",
            "heading": "Повтор",
            "label": a_first["label"],
            "summary": "Дубль из A",
            "text": a_first["text"],
        },
        {
            "doc": "new.md",
            "heading": "Повтор",
            "label": "умение" if a_first["label"] != "умение" else "факт",
            "summary": "Тот же текст, другая метка",
            "text": a_first["text"],
        },
        {
            "doc": "new.md",
            "heading": "Новое",
            "label": "факт",
            "summary": "Новая запись 1",
            "text": "Новая запись про интеграл и предел.",
        },
        {
            "doc": "new.md",
            "heading": "Новое",
            "label": "умение",
            "summary": "Новая запись 2",
            "text": "Умение вычислять интеграл по частям.",
        },
    ]


def _run(monkeypatch, fake: FakeKBLLM, capsys, *argv: str) -> tuple[int, str, str]:
    monkeypatch.setattr(cli, "LLM", lambda **kwargs: fake)
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _json_out(monkeypatch, fake: FakeKBLLM, capsys, *argv: str):
    code, out, err = _run(monkeypatch, fake, capsys, *argv)
    assert code == 0, err
    return json.loads(out)


@pytest.fixture
def journals(tmp_path: Path) -> tuple[Path, Path]:
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    _write_journal(path_a, _rows_a())
    _write_journal(path_b, _rows_b())
    return path_a, path_b


def test_build_then_query_then_add_then_merge(tmp_path: Path, monkeypatch, capsys, journals):
    journal_a, journal_b = journals
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"
    db_added = tmp_path / "added.db"
    db_merged = tmp_path / "merged.db"
    fake = FakeKBLLM()

    # --- build -----------------------------------------------------------
    code, out, err = _run(
        monkeypatch, fake, capsys,
        "build", "--journal", str(journal_a), "--db", str(db_a),
        "--leaf-cap", "2", "--max-depth", "3", "--batch-size", "4",
    )
    assert code == 0, err
    assert "импортирован" in out
    assert fake.ensure_calls == 1

    with Store.open(db_a, readonly=True) as store:
        overview = store.overview()
        assert overview["records"] == 12
        assert overview["unplaced"] == 0
        assert overview["labels"] == {"факт": 4, "закон": 4, "умение": 4}
        assert overview["journals"] == 1
        assert overview["max_depth"] >= 2
        assert store.check() == []
        root = store.top_nodes()[0]
        assert root["title"] == "Корпус"
        assert root["summary"]
        # leaf_cap=2 forces splitting of the big top topics
        assert any(store.children(node["node_id"]) for node in store.children(root["node_id"]))

        def _first_record(node_id: int) -> str | None:
            records = store.node_records(node_id)
            if records:
                return records[0]["uid"]
            for child in store.children(node_id):
                found = _first_record(child["node_id"])
                if found:
                    return found
            return None

        one_uid = _first_record(root["node_id"])
        assert one_uid, "no record attached anywhere in the tree"

    # --- read commands ---------------------------------------------------
    outline = _json_out(monkeypatch, fake, capsys, "outline", "--db", str(db_a), "--depth", "2", "--json")
    assert outline["node"]["title"] == "Корпус"
    assert outline["children"]
    assert outline["node"]["counts"]["total"] == 12

    stats = _json_out(monkeypatch, fake, capsys, "stats", "--db", str(db_a), "--json")
    assert stats["records"] == 12 and stats["unplaced"] == 0

    record = _json_out(monkeypatch, fake, capsys, "record", "--db", str(db_a), one_uid, "--json")
    assert record["record"]["uid"] == one_uid
    assert record["occurrences"] and record["path"]
    assert record["node"]["node_id"] == record["path"][-1]["node_id"]

    path = _json_out(monkeypatch, fake, capsys, "path", "--db", str(db_a), one_uid, "--json")
    assert path["uid"] == one_uid and path["path"][0]["title"] == "Корпус"

    found = _json_out(monkeypatch, fake, capsys, "find", "--db", str(db_a), "матрица", "--json")
    assert found["records"], "record text search must find 'Матрица'"
    assert all(item["label"] in {"факт", "закон", "умение"} for item in found["records"])
    # a query matching node titles/summaries returns node hits
    nodes_found = _json_out(monkeypatch, fake, capsys, "find", "--db", str(db_a), "Тема", "--json")
    assert nodes_found["nodes"]
    assert all(item["title"].startswith("Тема") for item in nodes_found["nodes"])
    # --label filters both node hits (subtree has the label) and records
    only_law = _json_out(
        monkeypatch, fake, capsys, "find", "--db", str(db_a), "матрица", "--label", "закон", "--json"
    )
    assert only_law["records"] and all(item["label"] == "закон" for item in only_law["records"])

    code, out, err = _run(monkeypatch, fake, capsys, "check", "--db", str(db_a))
    assert code == 0 and out.strip() == "ok"

    # --- add -------------------------------------------------------------
    code, out, err = _run(
        monkeypatch, fake, capsys,
        "add", "--db", str(db_a), "--journal", str(journal_b),
        "--leaf-cap", "2", "--max-depth", "3", "--batch-size", "4",
    )
    assert code == 0, err
    with Store.open(db_a, readonly=True) as store:
        after_add = store.overview()
        assert store.check() == []
        after_add_uids = {r["uid"] for r in store.iter_records()}
    with Store.open(db_a, readonly=True) as store:
        occurrences = store.occurrences(one_uid)
    # duplicate text+label from B gave a second occurrence; other-label variant is new
    assert len(occurrences) == 2
    a_uids = {record_uid(row["text"], row["label"]) for row in _rows_a()}
    b_uids = {record_uid(row["text"], row["label"]) for row in _rows_b()}
    assert after_add_uids == a_uids | b_uids
    assert after_add["records"] == len(a_uids | b_uids)
    assert after_add["journals"] == 2

    # second add of the same journal changes nothing
    code, out, err = _run(monkeypatch, fake, capsys, "add", "--db", str(db_a), "--journal", str(journal_b))
    assert code == 0, err
    assert "пропущен" in out
    with Store.open(db_a, readonly=True) as store:
        again = store.overview()
    assert again["records"] == after_add["records"]
    assert again["occurrences"] == after_add["occurrences"]
    assert again["nodes"] == after_add["nodes"]

    # --- merge two separately built DBs ----------------------------------
    code, out, err = _run(
        monkeypatch, fake, capsys,
        "build", "--journal", str(journal_b), "--db", str(db_b),
        "--leaf-cap", "2", "--max-depth", "3", "--batch-size", "4",
    )
    assert code == 0, err
    bytes_a = db_a.read_bytes()
    bytes_b = db_b.read_bytes()

    code, out, err = _run(
        monkeypatch, fake, capsys,
        "merge", "--a", str(db_a), "--b", str(db_b), "--out", str(db_merged),
        "--leaf-cap", "2", "--max-depth", "3", "--batch-size", "4",
    )
    assert code == 0, err
    assert db_a.read_bytes() == bytes_a
    assert db_b.read_bytes() == bytes_b

    with Store.open(db_merged, readonly=True) as store:
        merged = store.overview()
        assert store.check() == []
        merged_uids = {r["uid"] for r in store.iter_records()}
    assert merged_uids == a_uids | b_uids
    assert merged["records"] == after_add["records"]
    assert merged["unplaced"] == 0
    assert merged["journals"] == 2
    # the duplicate from B is present as a second occurrence in the merged DB
    with Store.open(db_merged, readonly=True) as store:
        assert len(store.occurrences(one_uid)) == 2

    # merging a database with itself is idempotent
    code, out, err = _run(
        monkeypatch, fake, capsys,
        "merge", "--a", str(db_merged), "--b", str(db_merged), "--out", str(tmp_path / "self.db"),
    )
    assert code == 0, err
    with Store.open(tmp_path / "self.db", readonly=True) as store:
        self_overview = store.overview()
        assert store.check() == []
    assert self_overview["records"] == merged["records"]
    assert self_overview["occurrences"] == merged["occurrences"]
    assert self_overview["nodes"] == merged["nodes"]

    # merging into an existing --out requires --overwrite
    code, out, err = _run(
        monkeypatch, fake, capsys,
        "merge", "--a", str(db_a), "--b", str(db_b), "--out", str(db_merged),
    )
    assert code == 2 and "error:" in err


def test_add_empty_journal_exits_2_without_journal_row(
    tmp_path: Path, monkeypatch, capsys, journals
):
    journal_a, _journal_b = journals
    db = tmp_path / "db.db"
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n   \n", encoding="utf-8")
    fake = FakeKBLLM()

    code, _out, err = _run(
        monkeypatch, fake, capsys,
        "build", "--journal", str(journal_a), "--db", str(db),
    )
    assert code == 0, err
    with Store.open(db, readonly=True) as store:
        journals_before = store.overview()["journals"]

    code, out, err = _run(
        monkeypatch, fake, capsys,
        "add", "--db", str(db), "--journal", str(empty),
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "journal has no records" in err
    with Store.open(db, readonly=True) as store:
        assert store.overview()["journals"] == journals_before
        assert store.check() == []


def test_add_into_tree_less_db_builds_tree(tmp_path: Path, monkeypatch, capsys):
    journal_a = tmp_path / "a.jsonl"
    _write_journal(journal_a, _rows_a()[:4])
    db = tmp_path / "db.db"
    fake = FakeKBLLM()

    # Import records without building a tree: an interrupted add leaves exactly this.
    from source.kb.importer import import_journal

    with Store.create(db) as store:
        import_journal(store, journal_a)
        assert store.overview()["unplaced"] == 4
        assert store.top_nodes() == []

    code, out, err = _run(
        monkeypatch, fake, capsys,
        "add", "--db", str(db), "--journal", str(journal_a),
        "--leaf-cap", "2", "--max-depth", "3", "--batch-size", "4",
    )
    assert code == 0, err
    with Store.open(db, readonly=True) as store:
        overview = store.overview()
        assert overview["unplaced"] == 0
        assert overview["records"] == 4
        assert store.top_nodes()[0]["title"] == "Корпус"
        assert store.check() == []
