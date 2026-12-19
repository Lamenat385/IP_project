from __future__ import annotations

from pathlib import Path

import pytest

from source.web import kbops
from source.web.paths import MODULE_DB_MAKER
from source.web.validation import SettingsError


def test_schema_and_normalize():
    schema = kbops.schema()
    assert schema["scope"] == "kb"
    keys = [f["key"] for g in schema["groups"] for f in g["fields"]]
    assert sorted(keys) == sorted(k for k in kbops.KB_DEFAULTS if k != "overwrite")
    assert schema["presets"]

    values = kbops.normalize_settings({})
    assert values["leaf_cap"] == 20 and values["max_depth"] == 4
    assert values["overwrite"] is False
    assert kbops.normalize_settings({"overwrite": "true", "leaf_cap": "30"})["leaf_cap"] == 30

    for payload in (
        {"timeout": 0},
        {"max_tokens": 0},
        {"leaf_cap": 0},
        {"max_depth": -1},
        {"batch_size": 0},
        {"llm_url": " "},
    ):
        with pytest.raises(SettingsError):
            kbops.normalize_settings(payload)


def test_build_command_build(tmp_path):
    journal = tmp_path / "journal.jsonl"
    journal.write_text("{}\n", encoding="utf-8")
    db = tmp_path / "new.db"
    step = kbops.build_command(
        "build",
        {
            "journals": [str(journal)],
            "db": str(db),
            "llm_url": "http://127.0.0.1:9999/",
            "model": "m1",
            "timeout": 60,
            "max_tokens": 2048,
            "leaf_cap": 15,
            "max_depth": 3,
            "batch_size": 30,
        },
        python="PY",
    )
    argv = step["argv"]
    assert argv[:3] == ["PY", "kb.py", "build"]
    assert step["cwd"] == str(MODULE_DB_MAKER)
    assert step["meta"]["operation"] == "build"
    def pair(flag: str) -> str:
        return argv[argv.index(flag) + 1]
    assert pair("--journal") == str(journal.resolve())
    assert pair("--db") == str(db.resolve())
    assert pair("--llm-url") == "http://127.0.0.1:9999"
    assert pair("--model") == "m1"
    assert pair("--timeout") == "60"
    assert pair("--max-tokens") == "2048"
    assert pair("--leaf-cap") == "15"
    assert pair("--max-depth") == "3"
    assert pair("--batch-size") == "30"
    assert "--overwrite" not in argv

    # existing target needs explicit overwrite
    db.write_bytes(b"old")
    with pytest.raises(SettingsError):
        kbops.build_command("build", {"journals": [str(journal)], "db": str(db)}, python="PY")
    overwrite = kbops.build_command(
        "build",
        {"journals": [str(journal)], "db": str(db), "overwrite": True},
        python="PY",
    )
    assert "--overwrite" in overwrite["argv"]

    with pytest.raises(SettingsError):
        kbops.build_command("build", {"journals": [], "db": str(tmp_path / "x.db")}, python="PY")
    with pytest.raises(SettingsError):
        kbops.build_command(
            "build",
            {"journals": [str(tmp_path / "missing.jsonl")], "db": str(tmp_path / "x.db")},
            python="PY",
        )


def test_build_command_add_and_merge(tmp_path):
    db = tmp_path / "a.db"
    db.write_bytes(b"a")
    db2 = tmp_path / "b.db"
    db2.write_bytes(b"b")
    journal = tmp_path / "journal.jsonl"
    journal.write_text("{}\n", encoding="utf-8")

    add = kbops.build_command(
        "add", {"db": str(db), "journals": [str(journal)]}, python="PY"
    )
    assert add["argv"][:3] == ["PY", "kb.py", "add"]
    assert add["argv"][add["argv"].index("--db") + 1] == str(db.resolve())
    assert add["argv"][add["argv"].index("--journal") + 1] == str(journal.resolve())
    assert add["meta"]["operation"] == "add"
    with pytest.raises(SettingsError):
        kbops.build_command("add", {"db": str(tmp_path / "missing.db"), "journals": [str(journal)]}, python="PY")
    with pytest.raises(SettingsError):
        kbops.build_command("add", {"db": "", "journals": [str(journal)]}, python="PY")
    with pytest.raises(SettingsError):
        kbops.build_command("add", {"db": str(db), "journals": []}, python="PY")

    out = tmp_path / "out.db"
    merge = kbops.build_command(
        "merge", {"a": str(db), "b": str(db2), "out": str(out)}, python="PY"
    )
    assert merge["argv"][:3] == ["PY", "kb.py", "merge"]
    assert merge["argv"][merge["argv"].index("--a") + 1] == str(db.resolve())
    assert merge["argv"][merge["argv"].index("--b") + 1] == str(db2.resolve())
    assert merge["argv"][merge["argv"].index("--out") + 1] == str(out.resolve())
    assert "--overwrite" not in merge["argv"]
    assert merge["meta"]["out"] == str(out.resolve())

    with pytest.raises(SettingsError):
        kbops.build_command("merge", {"a": str(db), "b": str(db2), "out": str(db)}, python="PY")
    with pytest.raises(SettingsError):
        kbops.build_command("merge", {"a": str(db), "b": str(tmp_path / "nope.db"), "out": str(out)}, python="PY")

    out.write_bytes(b"exists")
    with pytest.raises(SettingsError):
        kbops.build_command("merge", {"a": str(db), "b": str(db2), "out": str(out)}, python="PY")
    merge_over = kbops.build_command(
        "merge", {"a": str(db), "b": str(db2), "out": str(out), "overwrite": "true"}, python="PY"
    )
    assert "--overwrite" in merge_over["argv"]

    with pytest.raises(SettingsError):
        kbops.build_command("unknown", {}, python="PY")


def test_inventory_lists(tmp_path, make_kb, monkeypatch):
    monkeypatch.setenv("IP_WORKSPACE_DIR", str(tmp_path))
    data_dir = tmp_path / "databases"
    data_dir.mkdir()
    good = make_kb(
        data_dir / "good.db",
        nodes=[{"node_id": 1, "parent_id": None, "title": "Корпус"}],
        records=[
            {"uid": "u1", "label": "факт", "summary": "s", "text": "t", "node_id": 1}
        ],
        occurrences=[{"journal_id": 1, "source_id": "E1", "uid": "u1", "doc": "d.pdf"}],
    )
    broken = data_dir / "broken.db"
    broken.write_bytes(b"not a sqlite database")
    journals_dir = tmp_path / "journals"
    jdir = journals_dir / "journal_20260101_000000"
    jdir.mkdir(parents=True)
    (jdir / "journal.jsonl").write_text(
        '{"id":"E1","label":"факт","summary":"s","text":"t","position":{"doc":"d.pdf"}}\n',
        encoding="utf-8",
    )
    logs = journals_dir / "logs"
    logs.mkdir()
    (logs / "events_1.jsonl").write_text("{}\n", encoding="utf-8")

    dbs = kbops.list_databases()
    assert len(dbs) == 2
    by_name = {item["name"]: item for item in dbs}
    assert by_name["good.db"]["valid"] is True
    assert by_name["good.db"]["summary"]["records"] == 1
    assert by_name["good.db"]["path"] == str(good.resolve())
    assert by_name["broken.db"]["valid"] is False
    assert by_name["broken.db"]["error"]

    journals = kbops.list_journals()
    assert [item["id"] for item in journals] == ["journal_20260101_000000"]
    assert journals[0]["records"] == 1
    assert journals[0]["state"] is None
