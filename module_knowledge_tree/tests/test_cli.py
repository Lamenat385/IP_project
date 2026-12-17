"""Offline tests for the knowledge-tree CLI (``source/kb/cli.py``, ``kb.py``)."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from source.kb import cli
from source.kb.importer import ImportResult
from source.kb.llm import LLMUnavailable
from source.kb.schema import record_uid
from source.kb.store import Store, StoreError


# --------------------------------------------------------------------------- #
# Fixture: hand-built store with tree, records, occurrences
# --------------------------------------------------------------------------- #
def _insert(
    store: Store,
    journal_id: int,
    source_id: str,
    text: str,
    label: str,
    summary: str,
    **occ_kwargs,
) -> str:
    uid = record_uid(text, label)
    store.insert_record_if_new(uid, label, summary, text)
    store.insert_occurrence(journal_id, source_id, uid, **occ_kwargs)
    return uid


@pytest.fixture
def kb_db(tmp_path) -> dict:
    """A small complete database:

    root(1) Корпус
      math(2) Матрицы — r1(факт), r2(умение)
        sub(3) Определители — r3(факт)
      laws(4) Законы — r4(закон)
    r5(факт) — unplaced.
    """

    path = tmp_path / "kb.sqlite"
    with Store.create(path) as store:
        j1 = store.begin_journal("sha-1", "j1.jsonl")
        j2 = store.begin_journal("sha-2", "j2.jsonl")

        r1 = _insert(
            store, j1, "E000001",
            "Матрица — это таблица чисел", "факт", "Матрица — таблица чисел",
            doc="math.pdf", block_id="b1", heading_path=["Глава 1", "Матрицы"],
            char_start=10, char_end=40, line_start=2, line_end=4,
        )
        store.insert_occurrence(
            j2, "E000001", r1,
            doc="math2.pdf", block_id="b9",
            heading_path=["Приложение"], char_start=0, char_end=30,
            line_start=1, line_end=2,
        )
        r2 = _insert(
            store, j1, "E000002",
            "Умножение матриц", "умение", "Как умножать матрицы",
            doc="math.pdf", block_id="b2",
        )
        r3 = _insert(
            store, j1, "E000003",
            "Определитель матрицы", "факт", "Определитель — число",
            doc="math.pdf", block_id="b3",
        )
        r4 = _insert(
            store, j1, "E000004",
            "Закон о матрицах", "закон", "Норма о матрицах",
            doc="law.pdf", block_id="b4",
        )
        r5 = _insert(
            store, j1, "E000005",
            "Свободная запись", "факт", "Без узла",
            doc="free.pdf", block_id="b5",
        )
        store.finish_journal(
            j1, records_total=5, records_new=5, records_dup=0
        )
        store.finish_journal(
            j2, records_total=1, records_new=0, records_dup=1
        )

        root = store.create_node(
            parent_id=None, title="Корпус", summary="Весь корпус",
            keywords=["корпус"],
        )
        math = store.create_node(
            parent_id=root, title="Матрицы",
            summary="Операции с матрицами",
            keywords=["матрица", "линейная алгебра"],
        )
        sub = store.create_node(
            parent_id=math, title="Определители",
            summary="Определитель матрицы",
            keywords=["определитель"],
        )
        laws = store.create_node(
            parent_id=root, title="Законы", summary="Правовые нормы",
            keywords=["закон"],
        )
        store.attach_records(math, [r1, r2])
        store.attach_records(sub, [r3])
        store.attach_records(laws, [r4])

    return {
        "path": path,
        "root": root,
        "math": math,
        "sub": sub,
        "laws": laws,
        "r1": r1,
        "r2": r2,
        "r3": r3,
        "r4": r4,
        "r5": r5,
    }


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --------------------------------------------------------------------------- #
# outline
# --------------------------------------------------------------------------- #
def test_outline_default_text(kb_db, capsys):
    code, out, err = _run(capsys, "outline", "--db", str(kb_db["path"]))
    assert code == 0
    assert err == ""
    lines = out.splitlines()
    assert lines[0] == f"[{kb_db['root']}] Корпус — записей 4"
    assert f"  [{kb_db['math']}] Матрицы — записей 3" in lines
    assert f"    [{kb_db['sub']}] Определители — записей 1" in lines
    assert f"  [{kb_db['laws']}] Законы — записей 1" in lines


def test_outline_depth_and_node(kb_db, capsys):
    code, out, _ = _run(
        capsys, "outline", "--db", str(kb_db["path"]), "--depth", "1"
    )
    assert code == 0
    assert "Определители" not in out
    assert "Законы" in out

    code, out, _ = _run(
        capsys, "outline", "--db", str(kb_db["path"]),
        "--node", str(kb_db["math"]), "--depth", "1",
    )
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == f"[{kb_db['math']}] Матрицы — записей 3"
    assert lines[1] == f"  [{kb_db['sub']}] Определители — записей 1"

    code, out, _ = _run(
        capsys, "outline", "--db", str(kb_db["path"]),
        "--node", str(kb_db["math"]), "--depth", "0",
    )
    assert code == 0
    assert out.strip().count("\n") == 0
    assert "Определители" not in out


def test_outline_json_nested(kb_db, capsys):
    code, out, _ = _run(
        capsys, "outline", "--db", str(kb_db["path"]), "--json"
    )
    assert code == 0
    data = json.loads(out)
    assert data["node"]["node_id"] == kb_db["root"]
    assert data["node"]["title"] == "Корпус"
    assert data["node"]["counts"]["total"] == 4
    assert data["node"]["counts"]["факт"] == 2
    assert len(data["children"]) == 2
    math_item = data["children"][0]
    assert math_item["node"]["node_id"] == kb_db["math"]
    assert math_item["node"]["counts"]["total"] == 3
    assert len(math_item["children"]) == 1
    sub_item = math_item["children"][0]
    assert sub_item["node"]["node_id"] == kb_db["sub"]
    assert sub_item["node"]["counts"]["total"] == 1
    assert sub_item["children"] == []

    code, out, _ = _run(
        capsys, "outline", "--db", str(kb_db["path"]),
        "--node", str(kb_db["math"]), "--depth", "0", "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert data["node"]["node_id"] == kb_db["math"]
    assert data["children"] == []


def test_outline_empty_tree(tmp_path, capsys):
    path = tmp_path / "empty.sqlite"
    with Store.create(path):
        pass
    code, out, _ = _run(capsys, "outline", "--db", str(path))
    assert code == 0
    assert out.strip() == "дерево пусто"

    code, out, _ = _run(capsys, "outline", "--db", str(path), "--json")
    assert code == 0
    assert json.loads(out) == {"node": None, "children": []}


def test_outline_unknown_node(kb_db, capsys):
    code, out, err = _run(
        capsys, "outline", "--db", str(kb_db["path"]), "--node", "999"
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "999" in err


# --------------------------------------------------------------------------- #
# show
# --------------------------------------------------------------------------- #
def test_show_text(kb_db, capsys):
    code, out, err = _run(
        capsys, "show", "--db", str(kb_db["path"]), str(kb_db["math"])
    )
    assert code == 0
    assert err == ""
    assert f"[{kb_db['math']}] Матрицы" in out
    assert "Сводка: Операции с матрицами" in out
    assert "Ключевые слова: матрица, линейная алгебра" in out
    assert "Дети:" in out
    assert "Записи:" in out
    assert kb_db["r1"] in out
    assert kb_db["r2"] in out
    assert f"[{kb_db['sub']}] Определители — записей 1" in out
    assert "Прямых записей: 2" in out


def test_show_limit_and_json(kb_db, capsys):
    code, out, _ = _run(
        capsys, "show", "--db", str(kb_db["path"]),
        str(kb_db["math"]), "--limit", "1",
    )
    assert code == 0
    assert kb_db["r1"] in out
    assert kb_db["r2"] not in out
    assert "показано 1 из 2" in out

    code, out, _ = _run(
        capsys, "show", "--db", str(kb_db["path"]),
        str(kb_db["math"]), "--limit", "1", "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert data["node"]["node_id"] == kb_db["math"]
    assert data["node"]["counts"]["total"] == 3
    assert data["node"]["direct_records"] == 2
    assert len(data["children"]) == 1
    child = data["children"][0]
    assert set(child) == {"node_id", "title", "summary", "depth", "counts"}
    assert child["node_id"] == kb_db["sub"]
    assert child["counts"]["total"] == 1
    assert len(data["records"]) == 1
    record = data["records"][0]
    assert set(record) == {"uid", "label", "summary"}
    assert record["uid"] == kb_db["r1"]


def test_show_unknown_node(kb_db, capsys):
    code, out, err = _run(
        capsys, "show", "--db", str(kb_db["path"]), "999"
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")


# --------------------------------------------------------------------------- #
# find
# --------------------------------------------------------------------------- #
def test_find_text_and_json(kb_db, capsys):
    code, out, err = _run(
        capsys, "find", "--db", str(kb_db["path"]), "матриц"
    )
    assert code == 0
    assert err == ""
    assert "Узлы:" in out
    assert "Записи:" in out
    assert "Матрицы" in out
    assert "Определители" in out
    assert kb_db["r4"] in out

    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), "матриц", "--json"
    )
    assert code == 0
    data = json.loads(out)
    assert set(data) == {"nodes", "records"}
    node_ids = {item["node_id"] for item in data["nodes"]}
    assert node_ids == {kb_db["math"], kb_db["sub"]}
    record_uids = {item["uid"] for item in data["records"]}
    assert record_uids == {
        kb_db["r1"], kb_db["r2"], kb_db["r3"], kb_db["r4"]
    }


def test_find_empty_query(kb_db, capsys):
    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), "", "--json"
    )
    assert code == 0
    assert json.loads(out) == {"nodes": [], "records": []}

    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), ""
    )
    assert code == 0
    assert "Узлы:" in out
    assert "Записи:" in out


def test_find_label_filter(kb_db, capsys):
    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), "закон",
        "--label", "закон", "--json",
    )
    assert code == 0
    data = json.loads(out)
    node_ids = {item["node_id"] for item in data["nodes"]}
    assert node_ids == {kb_db["laws"]}
    assert [item["uid"] for item in data["records"]] == [kb_db["r4"]]

    # "матриц" matches math/sub nodes and r1..r4 records; filter by факт
    # keeps math/sub nodes (they have факт in the subtree) but only r1/r3.
    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), "матриц",
        "--label", "факт", "--json",
    )
    assert code == 0
    data = json.loads(out)
    node_ids = {item["node_id"] for item in data["nodes"]}
    assert node_ids == {kb_db["math"], kb_db["sub"]}
    record_uids = {item["uid"] for item in data["records"]}
    assert record_uids == {kb_db["r1"], kb_db["r3"]}

    # закон filter drops math/sub nodes (no закон in their subtrees).
    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), "матриц",
        "--label", "закон", "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert data["nodes"] == []
    assert {item["uid"] for item in data["records"]} == {kb_db["r4"]}


def test_find_limit(kb_db, capsys):
    code, out, _ = _run(
        capsys, "find", "--db", str(kb_db["path"]), "матриц",
        "--limit", "1", "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert len(data["nodes"]) == 1
    assert len(data["records"]) == 1


def test_find_label_node_candidate_pool(tmp_path, capsys):
    path = tmp_path / "pool.sqlite"
    with Store.create(path) as store:
        journal_id = store.begin_journal("sha-pool", "pool.jsonl")
        root = store.create_node(parent_id=None, title="Корпус")
        first = store.create_node(
            parent_id=root, title="Кристалл альфа", summary="",
            keywords=[],
        )
        second = store.create_node(
            parent_id=root, title="Кристалл бета", summary="",
            keywords=[],
        )
        ranked = store.find_nodes("кристалл", limit=10)
        ranked_ids = [int(node["node_id"]) for node in ranked]
        assert first in ranked_ids and second in ranked_ids
        # Only the second-ranked node subtree gets a record with the label.
        target_id = ranked_ids[1]
        other_id = ranked_ids[0]
        label_uid = record_uid("Закон о минералах", "закон")
        store.insert_record_if_new(
            label_uid, "закон", "Закон о минералах",
            "Твёрдое тело имеет значение",
        )
        store.insert_occurrence(journal_id, "E000001", label_uid)
        store.finish_journal(
            journal_id, records_total=1, records_new=1, records_dup=0
        )
        store.attach_records(target_id, [label_uid])

    code, out, err = _run(
        capsys, "find", "--db", str(path), "кристалл",
        "--label", "закон", "--limit", "1", "--json",
    )
    assert code == 0
    assert err == ""
    data = json.loads(out)
    assert [node["node_id"] for node in data["nodes"]] == [target_id]
    assert target_id != other_id
    assert data["records"] == []


# --------------------------------------------------------------------------- #
# record / path
# --------------------------------------------------------------------------- #
def test_record_text_and_json(kb_db, capsys):
    code, out, err = _run(
        capsys, "record", "--db", str(kb_db["path"]), kb_db["r1"]
    )
    assert code == 0
    assert err == ""
    assert "Метка: факт" in out
    assert "Сводка: Матрица — таблица чисел" in out
    assert "Текст: Матрица — это таблица чисел" in out
    assert "Источник:" in out
    assert "math.pdf" in out
    assert "math2.pdf" in out
    assert "E000001" in out
    assert "Матрицы" in out

    code, out, _ = _run(
        capsys, "record", "--db", str(kb_db["path"]),
        kb_db["r1"], "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert set(data) == {"record", "node", "occurrences", "path"}
    assert data["record"]["uid"] == kb_db["r1"]
    assert data["record"]["label"] == "факт"
    assert data["record"]["text"] == "Матрица — это таблица чисел"
    assert data["node"]["node_id"] == kb_db["math"]
    assert len(data["occurrences"]) == 2
    assert data["occurrences"][0]["doc"] == "math.pdf"
    assert data["occurrences"][0]["heading_path"] == ["Глава 1", "Матрицы"]
    assert [item["node_id"] for item in data["path"]] == [
        kb_db["root"], kb_db["math"]
    ]
    assert data["path"][0]["title"] == "Корпус"


def test_record_unplaced(kb_db, capsys):
    code, out, _ = _run(
        capsys, "record", "--db", str(kb_db["path"]),
        kb_db["r5"], "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert data["node"] is None
    assert data["path"] == []
    assert len(data["occurrences"]) == 1


def test_record_missing(kb_db, capsys):
    code, out, err = _run(
        capsys, "record", "--db", str(kb_db["path"]), "nope"
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")


def test_path_text_and_json(kb_db, capsys):
    code, out, err = _run(
        capsys, "path", "--db", str(kb_db["path"]), kb_db["r3"]
    )
    assert code == 0
    assert err == ""
    assert "Корпус" in out
    assert "Матрицы" in out
    assert "Определители" in out

    code, out, _ = _run(
        capsys, "path", "--db", str(kb_db["path"]),
        kb_db["r3"], "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert data["uid"] == kb_db["r3"]
    assert [item["node_id"] for item in data["path"]] == [
        kb_db["root"], kb_db["math"], kb_db["sub"]
    ]
    for item in data["path"]:
        assert set(item) == {"node_id", "title"}


def test_path_unplaced_and_missing(kb_db, capsys):
    code, out, err = _run(
        capsys, "path", "--db", str(kb_db["path"]), kb_db["r5"]
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "запись не привязана к дереву" in err

    code, out, err = _run(
        capsys, "path", "--db", str(kb_db["path"]), "nope"
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")


# --------------------------------------------------------------------------- #
# stats / check
# --------------------------------------------------------------------------- #
def test_stats_text(kb_db, capsys):
    code, out, err = _run(capsys, "stats", "--db", str(kb_db["path"]))
    assert code == 0
    assert err == ""
    assert "Записей: 5" in out
    assert "Журналов: 2" in out
    assert "Узлов: 4" in out
    assert "Без узла: 1" in out
    assert "факт 3" in out


def test_stats_json_matches_overview(kb_db, capsys):
    code, out, _ = _run(
        capsys, "stats", "--db", str(kb_db["path"]), "--json"
    )
    assert code == 0
    data = json.loads(out)
    with Store.open(kb_db["path"], readonly=True) as store:
        assert data == store.overview()
    assert data["records"] == 5
    assert data["unplaced"] == 1
    assert data["root_id"] == kb_db["root"]


def test_check_ok(kb_db, capsys):
    code, out, err = _run(capsys, "check", "--db", str(kb_db["path"]))
    assert code == 0
    assert out.strip() == "ok"
    assert err == ""


def test_check_violation(kb_db, capsys):
    with Store.open(kb_db["path"]) as store:
        store.conn.execute(
            "UPDATE nodes SET depth = 99 WHERE node_id = ?",
            (kb_db["math"],),
        )
    code, out, err = _run(capsys, "check", "--db", str(kb_db["path"]))
    assert code == 1
    assert out.strip() != "ok"
    assert "depth" in out
    assert err == ""


# --------------------------------------------------------------------------- #
# Argument parsing / missing files / exit codes
# --------------------------------------------------------------------------- #
def test_argparse_missing_db_exits_2():
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["outline"])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["build", "--db", "x.sqlite"])
    assert exc_info.value.code == 2


def test_missing_db_file(tmp_path, capsys):
    missing = tmp_path / "missing.sqlite"
    for argv in (
        ["outline", "--db", str(missing)],
        ["stats", "--db", str(missing)],
        ["check", "--db", str(missing)],
        ["find", "--db", str(missing), "запрос"],
        ["record", "--db", str(missing), "uid"],
        ["path", "--db", str(missing), "uid"],
        ["show", "--db", str(missing), "1"],
    ):
        code, out, err = _run(capsys, *argv)
        assert code == 2, argv
        assert out == ""
        assert err.startswith("error:")


def test_keyboard_interrupt_exit_130(monkeypatch, capsys):
    def boom(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_cmd_stats", boom)
    code, out, err = _run(capsys, "stats", "--db", "whatever.sqlite")
    assert code == 130
    assert out == ""
    assert err.startswith("error:")


def test_unexpected_error_exit_1(monkeypatch, capsys):
    def boom(_args):
        raise RuntimeError("сломалось")

    monkeypatch.setattr(cli, "_cmd_stats", boom)
    code, out, err = _run(capsys, "stats", "--db", "whatever.sqlite")
    assert code == 1
    assert out == ""
    assert err.startswith("error:")


# --------------------------------------------------------------------------- #
# build / add / merge wiring (fake build/merge modules in sys.modules)
# --------------------------------------------------------------------------- #
class FakeLLM:
    instances: list["FakeLLM"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.ensure_calls = 0
        self.events: list[str] = []
        FakeLLM.instances.append(self)

    def ensure_model(self):
        self.ensure_calls += 1
        self.events.append("ensure_model")
        return "fake-model"


@pytest.fixture
def fake_llm(monkeypatch):
    FakeLLM.instances = []
    monkeypatch.setattr(cli, "LLM", FakeLLM)
    return FakeLLM.instances


def _install_build(monkeypatch, handler):
    module = types.ModuleType("source.kb.build")
    module.build_database = handler
    monkeypatch.setitem(sys.modules, "source.kb.build", module)
    return module


def _install_merge(monkeypatch, *, add=None, merge=None):
    module = types.ModuleType("source.kb.merge")
    if add is not None:
        module.add_journal = add
    if merge is not None:
        module.merge_databases = merge
    monkeypatch.setitem(sys.modules, "source.kb.merge", module)
    return module


def test_build_wiring_flags_and_report(
    tmp_path, monkeypatch, fake_llm, capsys
):
    db = tmp_path / "out.sqlite"
    j1 = tmp_path / "a.jsonl"
    j2 = tmp_path / "b.jsonl"
    j1.write_text("", encoding="utf-8")
    j2.write_text("", encoding="utf-8")
    captured: dict = {}

    def fake_build_database(
        db_path, journal_paths, llm, *,
        overwrite=False, leaf_cap=20, max_depth=4, batch_size=60,
        progress=None,
    ):
        llm.events.append("build_database")
        captured.update(
            db_path=db_path,
            journal_paths=journal_paths,
            llm=llm,
            overwrite=overwrite,
            leaf_cap=leaf_cap,
            max_depth=max_depth,
            batch_size=batch_size,
            progress=progress,
        )
        return types.SimpleNamespace(
            imports=[
                ImportResult(1, "sha-1", str(j1), False, 5, 4, 1),
                ImportResult(2, "sha-2", str(j2), True, 2, 0, 2),
            ],
            tree=types.SimpleNamespace(
                records=5, units=2, topics=3, nodes_created=4,
                splits=1, fallback_splits=2, unresolved=3, refreshed=0,
            ),
        )

    _install_build(monkeypatch, fake_build_database)
    code, out, err = _run(
        capsys, "build",
        "--db", str(db),
        "--journal", str(j1), str(j2),
        "--overwrite",
        "--leaf-cap", "5",
        "--max-depth", "2",
        "--batch-size", "7",
        "--llm-url", "http://127.0.0.1:1234",
        "--model", "my-model",
        "--timeout", "12.5",
        "--max-tokens", "512",
    )
    assert code == 0
    assert err == ""
    assert len(fake_llm) == 1
    llm = fake_llm[0]
    assert llm.kwargs == {
        "base_url": "http://127.0.0.1:1234",
        "model": "my-model",
        "timeout": 12.5,
        "max_tokens": 512,
    }
    assert llm.ensure_calls == 1
    assert llm.events == ["ensure_model", "build_database"]

    assert isinstance(captured["db_path"], Path)
    assert captured["db_path"] == db
    assert captured["journal_paths"] == [j1, j2]
    assert all(isinstance(p, Path) for p in captured["journal_paths"])
    assert captured["llm"] is llm
    assert captured["overwrite"] is True
    assert captured["leaf_cap"] == 5
    assert captured["max_depth"] == 2
    assert captured["batch_size"] == 7

    assert str(j1) in out
    assert str(j2) in out
    assert "импортирован" in out
    assert "пропущен" in out
    assert "Узлов добавлено: 4" in out
    assert "Дроблений: 1" in out
    assert "фолбэк-дроблений: 2" in out
    assert "неразобранных: 3" in out
    assert "обновлено сводок: 0" in out


def test_build_defaults(tmp_path, monkeypatch, fake_llm, capsys):
    db = tmp_path / "out.sqlite"
    j1 = tmp_path / "a.jsonl"
    j1.write_text("", encoding="utf-8")
    captured: dict = {}

    def fake_build_database(
        db_path, journal_paths, llm, *,
        overwrite=False, leaf_cap=20, max_depth=4, batch_size=60,
        progress=None,
    ):
        captured.update(
            overwrite=overwrite, leaf_cap=leaf_cap,
            max_depth=max_depth, batch_size=batch_size,
        )
        return types.SimpleNamespace(
            imports=[],
            tree=types.SimpleNamespace(
                records=0, units=0, topics=0, nodes_created=0,
                splits=0, fallback_splits=0, unresolved=0, refreshed=0,
            ),
        )

    _install_build(monkeypatch, fake_build_database)
    code, out, err = _run(
        capsys, "build", "--db", str(db), "--journal", str(j1)
    )
    assert code == 0
    assert err == ""
    assert fake_llm[0].kwargs == {
        "base_url": "http://127.0.0.1:8080",
        "model": "",
        "timeout": 300.0,
        "max_tokens": 3072,
    }
    assert captured == {
        "overwrite": False, "leaf_cap": 20,
        "max_depth": 4, "batch_size": 60,
    }


def test_build_llm_unavailable(tmp_path, monkeypatch, capsys):
    called = False

    class UnavailableLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def ensure_model(self):
            raise LLMUnavailable("сервер недоступен")

    def fake_build_database(*args, **kwargs):
        nonlocal called
        called = True

    journal = tmp_path / "j.jsonl"
    journal.write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "LLM", UnavailableLLM)
    _install_build(monkeypatch, fake_build_database)
    code, out, err = _run(
        capsys, "build", "--db", str(tmp_path / "x.sqlite"),
        "--journal", str(journal),
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "сервер недоступен" in err
    assert called is False


def test_add_loops_over_journals(tmp_path, monkeypatch, fake_llm, capsys):
    db = tmp_path / "kb.sqlite"
    j1 = tmp_path / "a.jsonl"
    j2 = tmp_path / "b.jsonl"
    db.write_bytes(b"")
    j1.write_text("", encoding="utf-8")
    j2.write_text("", encoding="utf-8")
    calls: list[dict] = []

    def fake_add_journal(
        db_path, journal_path, llm, *,
        leaf_cap=20, max_depth=4, batch_size=60, progress=None,
    ):
        calls.append(
            {
                "db_path": db_path,
                "journal_path": journal_path,
                "llm": llm,
                "leaf_cap": leaf_cap,
                "max_depth": max_depth,
                "batch_size": batch_size,
            }
        )
        index = len(calls)
        imported = ImportResult(
            index, f"sha-{index}", str(journal_path),
            skipped=(index == 2),
            records_total=3, records_new=2, records_dup=1,
        )
        if index == 1:
            merge = types.SimpleNamespace(
                journals_added=1, records_added=2,
                records_existing=0, occurrences_added=2,
                nodes_matched=1, nodes_added=2, records_merged=2,
                splits=1, fallback_splits=0, refreshed=1,
            )
            return types.SimpleNamespace(
                imported=imported, pending=2, merge=merge
            )
        return types.SimpleNamespace(
            imported=imported, pending=0, merge=None
        )

    _install_merge(monkeypatch, add=fake_add_journal)
    code, out, err = _run(
        capsys, "add",
        "--db", str(db),
        "--journal", str(j1), str(j2),
        "--leaf-cap", "8",
        "--max-depth", "3",
        "--batch-size", "5",
        "--llm-url", "http://127.0.0.1:9999",
        "--model", "m1",
        "--timeout", "30",
        "--max-tokens", "1024",
    )
    assert code == 0
    assert err == ""
    llm = fake_llm[0]
    assert llm.kwargs == {
        "base_url": "http://127.0.0.1:9999",
        "model": "m1",
        "timeout": 30.0,
        "max_tokens": 1024,
    }
    assert llm.ensure_calls == 1
    assert len(calls) == 2
    assert [c["journal_path"] for c in calls] == [j1, j2]
    assert all(isinstance(c["journal_path"], Path) for c in calls)
    assert all(c["db_path"] == db for c in calls)
    assert all(isinstance(c["db_path"], Path) for c in calls)
    assert all(c["llm"] is llm for c in calls)
    assert all(c["leaf_cap"] == 8 for c in calls)
    assert all(c["max_depth"] == 3 for c in calls)
    assert all(c["batch_size"] == 5 for c in calls)

    assert "импортирован" in out
    assert "пропущен" in out
    assert "Ожидающих записей: 2" in out
    assert "Ожидающих записей: 0" in out
    assert "Журналов добавлено: 1" in out
    assert "Узлов добавлено: 2, сопоставлено: 1" in out
    assert "Дроблений: 1" in out
    assert "обновлено сводок: 1" in out


def test_merge_wiring_and_report(tmp_path, monkeypatch, fake_llm, capsys):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    out_path = tmp_path / "out.sqlite"
    a.write_bytes(b"")
    b.write_bytes(b"")
    captured: dict = {}

    def fake_merge_databases(
        a_path, b_path, out_path_arg, llm, *,
        overwrite=False, leaf_cap=20, max_depth=4, batch_size=60,
        progress=None,
    ):
        llm.events.append("merge_databases")
        captured.update(
            a_path=a_path, b_path=b_path, out_path=out_path_arg,
            llm=llm, overwrite=overwrite, leaf_cap=leaf_cap,
            max_depth=max_depth, batch_size=batch_size,
        )
        return types.SimpleNamespace(
            journals_added=1, records_added=3, records_existing=1,
            occurrences_added=3, nodes_matched=2, nodes_added=3,
            records_merged=2, splits=1, fallback_splits=1, refreshed=4,
        )

    _install_merge(monkeypatch, merge=fake_merge_databases)
    code, out, err = _run(
        capsys, "merge",
        "--a", str(a), "--b", str(b), "--out", str(out_path),
        "--overwrite",
        "--leaf-cap", "11", "--max-depth", "5", "--batch-size", "9",
        "--llm-url", "http://127.0.0.1:7777", "--model", "mm",
        "--timeout", "1.5", "--max-tokens", "2048",
    )
    assert code == 0
    assert err == ""
    llm = fake_llm[0]
    assert llm.kwargs == {
        "base_url": "http://127.0.0.1:7777",
        "model": "mm",
        "timeout": 1.5,
        "max_tokens": 2048,
    }
    assert llm.ensure_calls == 1
    assert llm.events == ["ensure_model", "merge_databases"]
    assert captured["a_path"] == a
    assert captured["b_path"] == b
    assert captured["out_path"] == out_path
    assert all(
        isinstance(captured[key], Path)
        for key in ("a_path", "b_path", "out_path")
    )
    assert captured["llm"] is llm
    assert captured["overwrite"] is True
    assert captured["leaf_cap"] == 11
    assert captured["max_depth"] == 5
    assert captured["batch_size"] == 9

    assert "Журналов добавлено: 1" in out
    assert "Записей добавлено: 3, уже было: 1, вхождений добавлено: 3" in out
    assert "Узлов добавлено: 3, сопоставлено: 2, записей слито: 2" in out
    assert "Дроблений: 1" in out
    assert "фолбэк-дроблений: 1" in out
    assert "обновлено сводок: 4" in out


def test_merge_store_error_exit_2(tmp_path, monkeypatch, fake_llm, capsys):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    a.write_bytes(b"")
    b.write_bytes(b"")

    def fake_merge_databases(*args, **kwargs):
        raise StoreError("out совпадает с a")

    _install_merge(monkeypatch, merge=fake_merge_databases)
    code, out, err = _run(
        capsys, "merge",
        "--a", str(a),
        "--b", str(b),
        "--out", str(a),
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "out совпадает с a" in err


def test_merge_llm_unavailable(tmp_path, monkeypatch, capsys):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    a.write_bytes(b"")
    b.write_bytes(b"")

    class UnavailableLLM:
        def __init__(self, **kwargs):
            pass

        def ensure_model(self):
            raise LLMUnavailable("нет модели")

    def fake_merge_databases(*args, **kwargs):
        raise AssertionError("must not be called")

    monkeypatch.setattr(cli, "LLM", UnavailableLLM)
    _install_merge(monkeypatch, merge=fake_merge_databases)
    code, out, err = _run(
        capsys, "merge",
        "--a", str(a),
        "--b", str(b),
        "--out", str(tmp_path / "c.sqlite"),
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "нет модели" in err


def test_missing_input_files_reported_before_model(tmp_path, monkeypatch, capsys):
    constructed: list[object] = []
    ensure_calls = 0

    class UnavailableLLM:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

        def ensure_model(self):
            nonlocal ensure_calls
            ensure_calls += 1
            raise LLMUnavailable("модель недоступна")

    monkeypatch.setattr(cli, "LLM", UnavailableLLM)
    _install_build(monkeypatch, lambda *a, **k: pytest.fail("build called"))
    _install_merge(
        monkeypatch,
        add=lambda *a, **k: pytest.fail("add called"),
        merge=lambda *a, **k: pytest.fail("merge called"),
    )
    missing_journal = tmp_path / "missing.jsonl"
    db = tmp_path / "db.sqlite"
    db.write_bytes(b"")

    cases = [
        (
            ["build", "--db", str(tmp_path / "x.sqlite"),
             "--journal", str(missing_journal)],
            str(missing_journal),
        ),
        (
            ["add", "--db", str(db), "--journal", str(missing_journal)],
            str(missing_journal),
        ),
        (
            ["merge", "--a", str(tmp_path / "missing_a.sqlite"),
             "--b", str(db), "--out", str(tmp_path / "out.sqlite")],
            str(tmp_path / "missing_a.sqlite"),
        ),
    ]
    for argv, expected_path in cases:
        code, out, err = _run(capsys, *argv)
        assert code == 2, argv
        assert out == ""
        assert err.startswith("error:")
        assert expected_path in err
        assert "модель недоступна" not in err
    assert constructed == []
    assert ensure_calls == 0


# --------------------------------------------------------------------------- #
# kb.py entrypoint
# --------------------------------------------------------------------------- #
def test_kb_entrypoint_help():
    module_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(module_root / "kb.py"), "--help"],
        capture_output=True,
        cwd=module_root,
    )
    assert result.returncode == 0
    for command in (
        b"build", b"add", b"merge", b"outline", b"show",
        b"find", b"record", b"path", b"stats", b"check",
    ):
        assert command in result.stdout
