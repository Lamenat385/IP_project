"""Shared pytest setup for ``module_tools``.

The module is imported as ``source.tools.*``: ``source/`` is a plain package
next to the tests (not an installed distribution), so the module root is added
to ``sys.path`` here.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

_SCHEMA = """
CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE records(
    uid TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    summary TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE nodes(
    node_id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id INTEGER REFERENCES nodes(node_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    keywords TEXT NOT NULL DEFAULT '[]',
    depth INTEGER NOT NULL DEFAULT 0,
    path TEXT NOT NULL DEFAULT '',
    dirty INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE node_records(
    node_id INTEGER NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    uid TEXT NOT NULL UNIQUE REFERENCES records(uid),
    PRIMARY KEY(node_id, uid)
);
"""


@pytest.fixture
def make_kb(tmp_path: Path):
    """Build a minimal knowledge-tree database.

    ``nodes`` is a list of dicts (``node_id``, ``parent_id``, ``title``,
    optional ``summary``, ``keywords``, ``depth``, ``path``).
    ``records`` is a list of dicts (``uid``, ``label``, ``summary``, ``text``,
    ``node_id``) attached in list order.
    """

    def build(
        nodes: list[dict[str, Any]],
        records: list[dict[str, Any]],
        *,
        name: str = "kb.db",
        schema_version: str = "1",
    ) -> Path:
        path = tmp_path / name
        conn = sqlite3.connect(str(path))
        try:
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT INTO meta(k, v) VALUES('schema_version', ?)",
                (schema_version,),
            )
            for node in nodes:
                conn.execute(
                    "INSERT INTO nodes(node_id, parent_id, title, summary, "
                    "keywords, depth, path, dirty) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(node["node_id"]),
                        node.get("parent_id"),
                        str(node["title"]),
                        str(node.get("summary", "")),
                        json.dumps(node.get("keywords", []), ensure_ascii=False),
                        int(node.get("depth", 0)),
                        str(node.get("path", node["node_id"])),
                        0,
                    ),
                )
            for record in records:
                conn.execute(
                    "INSERT INTO records(uid, label, summary, text) VALUES(?, ?, ?, ?)",
                    (
                        str(record["uid"]),
                        str(record["label"]),
                        str(record["summary"]),
                        str(record["text"]),
                    ),
                )
                conn.execute(
                    "INSERT INTO node_records(node_id, uid) VALUES(?, ?)",
                    (int(record["node_id"]), str(record["uid"])),
                )
            conn.commit()
        finally:
            conn.close()
        return path

    return build
