"""Tests for the read-only knowledge-tree reader."""

from __future__ import annotations

import sqlite3

import pytest

from source.tools.db import KnowledgeDB, KnowledgeDBError


def _nodes():
    return [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "path": "1"},
        {
            "node_id": 2,
            "parent_id": 1,
            "title": "Матрицы",
            "summary": "Операции с матрицами",
            "keywords": ["матрица", "умножение"],
            "depth": 1,
            "path": "1/2",
        },
        {
            "node_id": 3,
            "parent_id": 2,
            "title": "Умножение",
            "depth": 2,
            "path": "1/2/3",
        },
        {
            "node_id": 4,
            "parent_id": 1,
            "title": "Логика",
            "depth": 1,
            "path": "1/4",
        },
    ]


def _records():
    return [
        {"uid": "u1", "label": "факт", "summary": "Правило", "text": "A на B", "node_id": 3},
        {"uid": "u2", "label": "закон", "summary": "Второе", "text": "B на A", "node_id": 3},
        {"uid": "u3", "label": "умение", "summary": "Квантор", "text": "forall", "node_id": 4},
    ]


def test_open_reads_tree_and_records(make_kb):
    path = make_kb(_nodes(), _records())
    with KnowledgeDB.open(path) as db:
        tops = db.top_nodes()
        assert [node["title"] for node in tops] == ["Корпус"]
        root = tops[0]
        assert root["node_id"] == 1 and root["parent_id"] is None

        children = db.children(1)
        assert [node["node_id"] for node in children] == [2, 4]
        matrices = db.get_node(2)
        assert matrices["keywords"] == ["матрица", "умножение"]
        assert matrices["summary"] == "Операции с матрицами"
        assert [node["title"] for node in db.children(2)] == ["Умножение"]

        recs = db.records(3)
        assert [rec["uid"] for rec in recs] == ["u1", "u2"]
        assert recs[0]["label"] == "факт" and recs[0]["text"] == "A на B"
        assert db.records(2) == []

        assert [n["title"] for n in db.path_nodes(3)] == ["Корпус", "Матрицы", "Умножение"]
        assert db.path_nodes(999) == []
        assert db.subtree_count(1) == 3
        assert db.subtree_count(2) == 2
        assert db.subtree_count(3) == 2
        assert db.subtree_count(4) == 1
        assert db.subtree_count(999) == 0
        assert db.get_node(999) is None
        assert db.children(999) == []


def test_missing_database_raises(tmp_path):
    with pytest.raises(KnowledgeDBError, match="database not found"):
        KnowledgeDB.open(tmp_path / "nope.db")


def test_wrong_schema_version_raises(make_kb):
    path = make_kb(_nodes(), [], schema_version="99")
    with pytest.raises(KnowledgeDBError, match="unsupported schema_version"):
        KnowledgeDB.open(path)


def test_non_database_file_raises(tmp_path):
    path = tmp_path / "not-a-db.sqlite"
    path.write_text("not sqlite", encoding="utf-8")
    with pytest.raises(KnowledgeDBError):
        KnowledgeDB.open(path)


def test_missing_meta_table_raises(tmp_path):
    path = tmp_path / "empty.sqlite"
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE unrelated(x TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(KnowledgeDBError):
        KnowledgeDB.open(path)
