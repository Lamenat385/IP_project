"""Shared fixtures for module_web tests."""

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

SCHEMA_SQL = """
CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE journals(
  journal_id INTEGER PRIMARY KEY,
  sha256 TEXT NOT NULL UNIQUE,
  path TEXT NOT NULL DEFAULT '',
  imported_at TEXT NOT NULL,
  records_total INTEGER NOT NULL DEFAULT 0,
  records_new INTEGER NOT NULL DEFAULT 0,
  records_dup INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'done'
);
CREATE TABLE records(
  uid TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  summary TEXT NOT NULL,
  text TEXT NOT NULL
);
CREATE TABLE occurrences(
  journal_id INTEGER NOT NULL,
  source_id TEXT NOT NULL,
  uid TEXT NOT NULL,
  block_id TEXT NOT NULL DEFAULT '',
  doc TEXT NOT NULL DEFAULT '',
  heading_path TEXT NOT NULL DEFAULT '[]',
  char_start INTEGER NOT NULL DEFAULT 0,
  char_end INTEGER NOT NULL DEFAULT 0,
  line_start INTEGER NOT NULL DEFAULT 0,
  line_end INTEGER NOT NULL DEFAULT 0,
  run_id TEXT NOT NULL DEFAULT '',
  prompt_version TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (journal_id, source_id)
);
CREATE TABLE nodes(
  node_id INTEGER PRIMARY KEY AUTOINCREMENT,
  parent_id INTEGER,
  title TEXT NOT NULL,
  summary TEXT NOT NULL DEFAULT '',
  keywords TEXT NOT NULL DEFAULT '[]',
  depth INTEGER NOT NULL DEFAULT 0,
  path TEXT NOT NULL DEFAULT '',
  dirty INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE node_records(
  node_id INTEGER NOT NULL,
  uid TEXT NOT NULL UNIQUE,
  PRIMARY KEY (node_id, uid)
);
CREATE VIRTUAL TABLE nodes_fts USING fts5(
  node_id UNINDEXED, title, summary, keywords,
  tokenize='unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE records_fts USING fts5(
  uid UNINDEXED, summary, text,
  tokenize='unicode61 remove_diacritics 2'
);
CREATE TABLE llm_cache(
  prompt_hash TEXT PRIMARY KEY,
  model TEXT NOT NULL DEFAULT '',
  response TEXT NOT NULL,
  created_at TEXT NOT NULL
);
"""


def _keywords_text(value: Any) -> str:
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    if not value:
        return ""
    return str(value)


@pytest.fixture
def make_kb(tmp_path):
    """Create a knowledge-tree DB with the documented schema.

    Nodes are inserted in the given order (parents before children); missing
    ``depth``/``path`` are derived from ``parent_id``.
    """

    counter = {"n": 0}

    def build(
        path: Path | str | None = None,
        *,
        nodes: list[dict[str, Any]],
        records: list[dict[str, Any]],
        journals: list[dict[str, Any]] | None = None,
        occurrences: list[dict[str, Any]] | None = None,
        meta: dict[str, str] | None = None,
        sync_fts: bool = True,
    ) -> Path:
        if path is None:
            counter["n"] += 1
            path = tmp_path / f"kb_{counter['n']}.db"
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(target)
        try:
            conn.executescript(SCHEMA_SQL)
            meta_values = {
                "schema_version": "1",
                "kb_prompt_version": "2",
                "llm_model": "fake-model",
                "leaf_cap": "20",
                "max_depth": "4",
            }
            meta_values.update(meta or {})
            conn.executemany(
                "INSERT INTO meta(k, v) VALUES(?, ?)", list(meta_values.items())
            )

            computed: dict[int, tuple[int, str]] = {}
            for node in nodes:
                node_id = int(node["node_id"])
                parent = node.get("parent_id")
                if parent is None:
                    depth, node_path = 0, str(node_id)
                else:
                    parent_depth, parent_path = computed[int(parent)]
                    depth = parent_depth + 1
                    node_path = f"{parent_path}/{node_id}"
                depth = int(node.get("depth", depth))
                node_path = str(node.get("path", node_path))
                computed[node_id] = (depth, node_path)
                keywords = node.get("keywords") or []
                conn.execute(
                    "INSERT INTO nodes(node_id, parent_id, title, summary, keywords, "
                    "depth, path, dirty, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        node_id,
                        parent,
                        node.get("title", f"node {node_id}"),
                        node.get("summary", ""),
                        json.dumps(keywords, ensure_ascii=False),
                        depth,
                        node_path,
                        1 if node.get("dirty") else 0,
                        node.get("created_at", "2026-01-01T00:00:00Z"),
                    ),
                )
                if sync_fts:
                    conn.execute(
                        "INSERT INTO nodes_fts(node_id, title, summary, keywords) "
                        "VALUES(?, ?, ?, ?)",
                        (
                            node_id,
                            node.get("title", f"node {node_id}"),
                            node.get("summary", ""),
                            _keywords_text(keywords),
                        ),
                    )

            if journals is None:
                journals = [
                    {
                        "journal_id": 1,
                        "sha256": "a" * 64,
                        "path": "data/journal.jsonl",
                        "imported_at": "2026-01-01T00:00:00Z",
                        "records_total": len(records),
                        "records_new": len(records),
                        "records_dup": 0,
                        "status": "done",
                    }
                ]
            for journal in journals:
                conn.execute(
                    "INSERT INTO journals(journal_id, sha256, path, imported_at, "
                    "records_total, records_new, records_dup, status) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(journal["journal_id"]),
                        journal.get("sha256", f"{int(journal['journal_id']):064d}"),
                        journal.get("path", ""),
                        journal.get("imported_at", "2026-01-01T00:00:00Z"),
                        int(journal.get("records_total", 0)),
                        int(journal.get("records_new", 0)),
                        int(journal.get("records_dup", 0)),
                        journal.get("status", "done"),
                    ),
                )

            for record in records:
                uid = str(record["uid"])
                label = str(record.get("label", "факт"))
                summary = str(record.get("summary", ""))
                text = str(record.get("text", ""))
                conn.execute(
                    "INSERT INTO records(uid, label, summary, text) VALUES(?, ?, ?, ?)",
                    (uid, label, summary, text),
                )
                if sync_fts:
                    conn.execute(
                        "INSERT INTO records_fts(uid, summary, text) VALUES(?, ?, ?)",
                        (uid, summary, text),
                    )
                if record.get("node_id") is not None:
                    conn.execute(
                        "INSERT INTO node_records(node_id, uid) VALUES(?, ?)",
                        (int(record["node_id"]), uid),
                    )

            for occ in occurrences or []:
                heading = occ.get("heading_path") or []
                if not isinstance(heading, str):
                    heading = json.dumps(heading, ensure_ascii=False)
                conn.execute(
                    "INSERT INTO occurrences(journal_id, source_id, uid, block_id, doc, "
                    "heading_path, char_start, char_end, line_start, line_end, run_id, "
                    "prompt_version, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(occ.get("journal_id", 1)),
                        str(occ.get("source_id", "E000001")),
                        str(occ["uid"]),
                        str(occ.get("block_id", "")),
                        str(occ.get("doc", "")),
                        heading,
                        int(occ.get("char_start", 0)),
                        int(occ.get("char_end", 0)),
                        int(occ.get("line_start", 0)),
                        int(occ.get("line_end", 0)),
                        str(occ.get("run_id", "")),
                        str(occ.get("prompt_version", "")),
                        str(occ.get("created_at", "")),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return target

    return build
