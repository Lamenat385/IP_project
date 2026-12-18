"""SQLite storage layer for the knowledge tree.

See ``CONTRACT.md`` section 2 and 3 (``source/kb/store.py``) for the schema
and API contract.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .schema import (
    DEFAULT_LEAF_CAP,
    DEFAULT_MAX_DEPTH,
    LABELS,
    SCHEMA_VERSION,
)

__all__ = ["Store", "StoreError"]

SCHEMA_SQL = """
CREATE TABLE meta(
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
);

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
  journal_id INTEGER NOT NULL REFERENCES journals,
  source_id TEXT NOT NULL,
  uid TEXT NOT NULL REFERENCES records,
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
CREATE INDEX occurrences_uid ON occurrences(uid);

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
CREATE INDEX nodes_parent ON nodes(parent_id);
CREATE INDEX nodes_path ON nodes(path);

CREATE TABLE node_records(
  node_id INTEGER NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
  uid TEXT NOT NULL UNIQUE REFERENCES records(uid),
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

_DEFAULT_META = {
    "schema_version": str(SCHEMA_VERSION),
    "kb_prompt_version": "",
    "llm_model": "",
    "leaf_cap": str(DEFAULT_LEAF_CAP),
    "max_depth": str(DEFAULT_MAX_DEPTH),
}

_QUERY_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_INT_RE = re.compile(r"^-?[0-9]+$")

_NODE_COLUMNS = (
    "node_id, parent_id, title, summary, keywords, depth, path, dirty, created_at"
)
_OCCURRENCE_COLUMNS = (
    "journal_id, source_id, uid, block_id, doc, heading_path, "
    "char_start, char_end, line_start, line_end, run_id, prompt_version, created_at"
)


class StoreError(RuntimeError):
    """Raised for storage-level failures (bad paths, schema mismatch, ...)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _parse_list(value: Any) -> list[str]:
    """Parse a JSON string list; tolerate already-parsed lists and garbage."""

    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, tuple):
        return [str(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return []


def _keywords_fts(keywords: Sequence[str]) -> str:
    return " ".join(str(k) for k in keywords)


def _heading_path_list(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return [value] if value else []
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _heading_json(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(_heading_path_list(value), ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return json.dumps([str(item) for item in value], ensure_ascii=False)
    return "[]"


def _node_dict(row: sqlite3.Row) -> dict:
    node = dict(row)
    node["keywords"] = _parse_list(node.get("keywords"))
    return node


def _occurrence_dict(row: sqlite3.Row) -> dict:
    occ = dict(row)
    occ["heading_path"] = _heading_path_list(occ.get("heading_path"))
    return occ


def _fts_expression(query: str) -> str:
    words: list[str] = []
    seen: set[str] = set()
    for word in _QUERY_TOKEN_RE.findall(query or ""):
        if len(word) < 2 or word in seen:
            continue
        seen.add(word)
        words.append(word)
    # Quote every token so FTS operators/literals (AND/OR/NOT/NEAR/...) are
    # matched as literal words. Tokens come from ``_QUERY_TOKEN_RE`` and can
    # never contain a double quote, so no escaping is needed.
    return " OR ".join(f'"{word}"*' for word in words)


def _is_fts_syntax_error(exc: sqlite3.OperationalError) -> bool:
    """Whether ``exc`` looks like an FTS5 query-syntax error."""

    message = str(exc).lower()
    return (
        "fts5" in message
        or "syntax error" in message
        or "unterminated string" in message
        or "malformed match" in message
        or "unknown special query" in message
    )


class Store:
    """Handle to a knowledge-tree SQLite database."""

    def __init__(self, path: Path, conn: sqlite3.Connection, *, readonly: bool = False):
        self.path = path
        self._conn = conn
        self.readonly = readonly
        self._in_tx = 0

    # ------------------------------------------------------------------ setup
    @property
    def conn(self) -> sqlite3.Connection:
        """The underlying :mod:`sqlite3` connection (autocommit mode)."""

        return self._conn

    @classmethod
    def create(
        cls, path: Path | str, *, meta: Mapping[str, str] | None = None
    ) -> "Store":
        """Create a new database file; fail if ``path`` already exists."""

        db_path = Path(path)
        if db_path.exists():
            raise StoreError(f"database already exists: {db_path}")

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(db_path), isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA_SQL)

            values = dict(_DEFAULT_META)
            values["created_at"] = _now()
            if meta:
                for key, value in meta.items():
                    values[str(key)] = str(value)

            conn.execute("BEGIN")
            try:
                for key, value in values.items():
                    conn.execute(
                        "INSERT INTO meta(k, v) VALUES(?, ?) "
                        "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                        (key, value),
                    )
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        except Exception as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            for suffix in ("", "-wal", "-shm"):
                try:
                    candidate = Path(str(db_path) + suffix)
                    if candidate.exists():
                        candidate.unlink()
                except OSError:
                    pass
            if isinstance(exc, StoreError):
                raise
            raise StoreError(f"failed to create database {db_path}: {exc}") from exc

        return cls(db_path, conn, readonly=False)

    @classmethod
    def open(cls, path: Path | str, *, readonly: bool = False) -> "Store":
        """Open an existing database and verify ``meta.schema_version``."""

        db_path = Path(path)
        if not db_path.exists():
            raise StoreError(f"database not found: {db_path}")

        conn: sqlite3.Connection | None = None
        try:
            if readonly:
                uri = db_path.resolve().as_uri() + "?mode=ro"
                conn = sqlite3.connect(uri, uri=True, isolation_level=None)
            else:
                conn = sqlite3.connect(str(db_path), isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA foreign_keys = ON")
            if not readonly:
                conn.execute("PRAGMA journal_mode = WAL")
            row = conn.execute(
                "SELECT v FROM meta WHERE k = 'schema_version'"
            ).fetchone()
        except sqlite3.Error as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            raise StoreError(f"not a knowledge tree database {db_path}: {exc}") from exc

        if row is None:
            if conn is not None:
                conn.close()
            raise StoreError(f"missing schema_version in {db_path}")
        version = str(row[0])
        if version != str(SCHEMA_VERSION):
            if conn is not None:
                conn.close()
            raise StoreError(
                f"unsupported schema_version {version!r} in {db_path} "
                f"(expected {SCHEMA_VERSION})"
            )
        return cls(db_path, conn, readonly=readonly)

    def close(self) -> None:
        """Close the underlying connection (idempotent)."""

        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """``BEGIN IMMEDIATE`` / ``COMMIT`` / ``ROLLBACK``.

        Nested calls inside an already-open transaction use savepoints so
        higher-level operations can compose safely.
        """

        if self._in_tx == 0:
            self._conn.execute("BEGIN IMMEDIATE")
            self._in_tx = 1
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                self._in_tx = 0
                raise
            else:
                self._conn.execute("COMMIT")
                self._in_tx = 0
            return

        depth = self._in_tx
        savepoint = f"kb_sp_{depth}"
        self._conn.execute(f"SAVEPOINT {savepoint}")
        self._in_tx = depth + 1
        try:
            yield
        except BaseException:
            self._conn.execute(f"ROLLBACK TO {savepoint}")
            self._conn.execute(f"RELEASE {savepoint}")
            self._in_tx = depth
            raise
        else:
            self._conn.execute(f"RELEASE {savepoint}")
            self._in_tx = depth

    # ------------------------------------------------------------------- meta
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute(
            "SELECT v FROM meta WHERE k = ?", (key,)
        ).fetchone()
        return str(row[0]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO meta(k, v) VALUES(?, ?) "
                "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (str(key), str(value)),
            )

    def set_meta_many(self, values: Mapping[str, str]) -> None:
        with self.transaction():
            for key, value in values.items():
                self._conn.execute(
                    "INSERT INTO meta(k, v) VALUES(?, ?) "
                    "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                    (str(key), str(value)),
                )

    # ------------------------------------------------- journals / occ / recs
    def journal_by_sha(self, sha256: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM journals WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return dict(row) if row is not None else None

    def journal(self, journal_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM journals WHERE journal_id = ?", (journal_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def begin_journal(self, sha256: str, path: str) -> int:
        """Create a journal row or reset an unfinished one.

        Resetting deletes the journal's existing ``occurrences`` and sets
        ``status='importing'`` with zeroed counters.
        """

        with self.transaction():
            row = self._conn.execute(
                "SELECT journal_id FROM journals WHERE sha256 = ?", (sha256,)
            ).fetchone()
            now = _now()
            if row is None:
                cur = self._conn.execute(
                    "INSERT INTO journals(sha256, path, imported_at, status) "
                    "VALUES(?, ?, ?, 'importing')",
                    (sha256, str(path), now),
                )
                return int(cur.lastrowid)

            journal_id = int(row[0])
            self._conn.execute(
                "DELETE FROM occurrences WHERE journal_id = ?", (journal_id,)
            )
            self._conn.execute(
                "UPDATE journals SET path = ?, imported_at = ?, "
                "records_total = 0, records_new = 0, records_dup = 0, "
                "status = 'importing' WHERE journal_id = ?",
                (str(path), now, journal_id),
            )
            return journal_id

    def finish_journal(
        self,
        journal_id: int,
        *,
        records_total: int,
        records_new: int,
        records_dup: int,
    ) -> None:
        with self.transaction():
            self._conn.execute(
                "UPDATE journals SET records_total = ?, records_new = ?, "
                "records_dup = ?, status = 'done' WHERE journal_id = ?",
                (int(records_total), int(records_new), int(records_dup), journal_id),
            )

    def discard_journal(self, journal_id: int) -> int:
        """Remove a journal and all traces of its incomplete import.

        In one transaction: delete the journal's occurrences, delete its
        ``journals`` row, then delete every record left without any occurrence
        together with its ``records_fts`` row (and any node binding, if a ghost
        had somehow been attached). Records referenced by other journals are
        left untouched.

        Returns the number of orphan records removed.
        """

        with self.transaction():
            self._conn.execute(
                "DELETE FROM occurrences WHERE journal_id = ?", (journal_id,)
            )
            self._conn.execute(
                "DELETE FROM journals WHERE journal_id = ?", (journal_id,)
            )
            orphan_uids = [
                str(row[0])
                for row in self._conn.execute(
                    "SELECT r.uid FROM records r "
                    "LEFT JOIN occurrences o ON o.uid = r.uid "
                    "WHERE o.uid IS NULL ORDER BY r.uid"
                )
            ]
            if orphan_uids:
                self._conn.executemany(
                    "DELETE FROM node_records WHERE uid = ?",
                    [(uid,) for uid in orphan_uids],
                )
                self._conn.executemany(
                    "DELETE FROM records_fts WHERE uid = ?",
                    [(uid,) for uid in orphan_uids],
                )
                self._conn.executemany(
                    "DELETE FROM records WHERE uid = ?",
                    [(uid,) for uid in orphan_uids],
                )
            return len(orphan_uids)

    def insert_record_if_new(
        self, uid: str, label: str, summary: str, text: str
    ) -> bool:
        """Insert a canonical record and its FTS row; ``False`` if uid exists."""

        with self.transaction():
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO records(uid, label, summary, text) "
                "VALUES(?, ?, ?, ?)",
                (uid, label, summary, text),
            )
            if cur.rowcount > 0:
                self._conn.execute(
                    "INSERT INTO records_fts(uid, summary, text) VALUES(?, ?, ?)",
                    (uid, summary, text),
                )
                return True
            return False

    def insert_occurrence(
        self,
        journal_id: int,
        source_id: str,
        uid: str,
        *,
        block_id: str = "",
        doc: str = "",
        heading_path: Sequence[str] = (),
        char_start: int = 0,
        char_end: int = 0,
        line_start: int = 0,
        line_end: int = 0,
        run_id: str = "",
        prompt_version: str = "",
        created_at: str = "",
    ) -> bool:
        """Insert an occurrence (``INSERT OR IGNORE``); ``True`` if inserted."""

        with self.transaction():
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO occurrences("
                "journal_id, source_id, uid, block_id, doc, heading_path, "
                "char_start, char_end, line_start, line_end, run_id, "
                "prompt_version, created_at"
                ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    journal_id,
                    source_id,
                    uid,
                    block_id,
                    doc,
                    _heading_json(heading_path),
                    int(char_start),
                    int(char_end),
                    int(line_start),
                    int(line_end),
                    run_id,
                    prompt_version,
                    created_at,
                ),
            )
            return cur.rowcount > 0

    def record(self, uid: str) -> dict | None:
        row = self._conn.execute(
            "SELECT uid, label, summary, text FROM records WHERE uid = ?", (uid,)
        ).fetchone()
        return dict(row) if row is not None else None

    def occurrences(self, uid: str) -> list[dict]:
        rows = self._conn.execute(
            f"SELECT {_OCCURRENCE_COLUMNS} FROM occurrences WHERE uid = ? "
            "ORDER BY journal_id, source_id",
            (uid,),
        ).fetchall()
        return [_occurrence_dict(row) for row in rows]

    def iter_records(self) -> Iterator[dict]:
        cur = self._conn.execute(
            "SELECT uid, label, summary, text FROM records ORDER BY rowid"
        )
        for row in cur:
            yield dict(row)

    def iter_occurrences(self, journal_id: int | None = None) -> Iterator[dict]:
        if journal_id is None:
            cur = self._conn.execute(
                f"SELECT {_OCCURRENCE_COLUMNS} FROM occurrences "
                "ORDER BY journal_id, source_id"
            )
        else:
            cur = self._conn.execute(
                f"SELECT {_OCCURRENCE_COLUMNS} FROM occurrences "
                "WHERE journal_id = ? ORDER BY journal_id, source_id",
                (journal_id,),
            )
        for row in cur:
            yield _occurrence_dict(row)

    def unplaced_records(self) -> list[dict]:
        """Records not attached to any node, with their primary occurrence.

        Primary occurrence is the minimum ``(journal_id, source_id)``; rows are
        ordered by that pair. ``heading_path`` is returned as a list.
        """

        rows = self._conn.execute(
            """
            SELECT uid, label, summary, text, doc, heading_path,
                   journal_id, source_id, block_id
            FROM (
                SELECT r.uid AS uid,
                       r.label AS label,
                       r.summary AS summary,
                       r.text AS text,
                       o.doc AS doc,
                       o.heading_path AS heading_path,
                       o.journal_id AS journal_id,
                       o.source_id AS source_id,
                       o.block_id AS block_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY r.uid
                           ORDER BY o.journal_id, o.source_id
                       ) AS rn
                FROM records r
                JOIN occurrences o ON o.uid = r.uid
                WHERE NOT EXISTS (
                    SELECT 1 FROM node_records nr WHERE nr.uid = r.uid
                )
            )
            WHERE rn = 1
            ORDER BY journal_id, source_id
            """
        ).fetchall()
        result: list[dict] = []
        for row in rows:
            item = dict(row)
            item["heading_path"] = _heading_path_list(item.get("heading_path"))
            result.append(item)
        return result

    # ------------------------------------------------------------------ nodes
    def create_node(
        self,
        *,
        parent_id: int | None,
        title: str,
        summary: str = "",
        keywords: Sequence[str] = (),
        dirty: bool = False,
    ) -> int:
        """Create a node and its FTS row; ``depth``/``path`` derive from parent."""

        keyword_list = [str(k) for k in keywords]

        with self.transaction():
            if parent_id is not None:
                parent = self._conn.execute(
                    "SELECT depth, path FROM nodes WHERE node_id = ?",
                    (parent_id,),
                ).fetchone()
                if parent is None:
                    raise StoreError(f"parent node not found: {parent_id}")
                depth = int(parent["depth"]) + 1
                parent_path = str(parent["path"])
            else:
                depth = 0
                parent_path = ""

            cur = self._conn.execute(
                "INSERT INTO nodes(parent_id, title, summary, keywords, depth, "
                "path, dirty, created_at) VALUES(?, ?, ?, ?, ?, '', ?, ?)",
                (
                    parent_id,
                    title,
                    summary,
                    json.dumps(keyword_list, ensure_ascii=False),
                    depth,
                    int(bool(dirty)),
                    _now(),
                ),
            )
            node_id = int(cur.lastrowid)
            path = f"{parent_path}/{node_id}" if parent_id is not None else str(node_id)
            self._conn.execute(
                "UPDATE nodes SET path = ? WHERE node_id = ?", (path, node_id)
            )
            self._conn.execute(
                "INSERT INTO nodes_fts(rowid, node_id, title, summary, keywords) "
                "VALUES(?, ?, ?, ?, ?)",
                (node_id, node_id, title, summary, _keywords_fts(keyword_list)),
            )
            return node_id

    def get_node(self, node_id: int) -> dict | None:
        row = self._conn.execute(
            f"SELECT {_NODE_COLUMNS} FROM nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        return _node_dict(row) if row is not None else None

    def children(self, node_id: int) -> list[dict]:
        rows = self._conn.execute(
            f"SELECT {_NODE_COLUMNS} FROM nodes WHERE parent_id = ? "
            "ORDER BY node_id",
            (node_id,),
        ).fetchall()
        return [_node_dict(row) for row in rows]

    def update_node(
        self,
        node_id: int,
        *,
        title: str | None = None,
        summary: str | None = None,
        keywords: Sequence[str] | None = None,
        dirty: bool | None = None,
    ) -> None:
        """Update the supplied fields and refresh the node's FTS row."""

        with self.transaction():
            row = self._conn.execute(
                f"SELECT {_NODE_COLUMNS} FROM nodes WHERE node_id = ?",
                (node_id,),
            ).fetchone()
            if row is None:
                raise StoreError(f"node not found: {node_id}")
            current = _node_dict(row)

            new_title = current["title"] if title is None else title
            new_summary = current["summary"] if summary is None else summary
            if keywords is None:
                new_keywords = list(current["keywords"])
            else:
                new_keywords = [str(k) for k in keywords]
            new_dirty = int(current["dirty"]) if dirty is None else int(bool(dirty))

            self._conn.execute(
                "UPDATE nodes SET title = ?, summary = ?, keywords = ?, "
                "dirty = ? WHERE node_id = ?",
                (
                    new_title,
                    new_summary,
                    json.dumps(new_keywords, ensure_ascii=False),
                    new_dirty,
                    node_id,
                ),
            )
            self._conn.execute(
                "DELETE FROM nodes_fts WHERE rowid = ?", (node_id,)
            )
            self._conn.execute(
                "INSERT INTO nodes_fts(rowid, node_id, title, summary, keywords) "
                "VALUES(?, ?, ?, ?, ?)",
                (
                    node_id,
                    node_id,
                    new_title,
                    new_summary,
                    _keywords_fts(new_keywords),
                ),
            )

    def delete_node(self, node_id: int) -> None:
        """Delete a node and its subtree; its records become unplaced."""

        with self.transaction():
            row = self._conn.execute(
                "SELECT node_id FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if row is None:
                return
            subtree_rows = self._conn.execute(
                """
                WITH RECURSIVE sub(node_id) AS (
                    SELECT node_id FROM nodes WHERE node_id = ?
                    UNION ALL
                    SELECT n.node_id FROM nodes n
                    JOIN sub s ON n.parent_id = s.node_id
                )
                SELECT node_id FROM sub
                """,
                (node_id,),
            ).fetchall()
            subtree_ids = [int(r[0]) for r in subtree_rows]
            self._conn.executemany(
                "DELETE FROM nodes_fts WHERE rowid = ?",
                [(nid,) for nid in subtree_ids],
            )
            # ON DELETE CASCADE removes descendants and node_records.
            self._conn.execute("DELETE FROM nodes WHERE node_id = ?", (node_id,))

    def attach_records(self, node_id: int, uids: Sequence[str]) -> int:
        """Attach/transfer records to ``node_id``; return number of attachments.

        A record already attached elsewhere is moved (and appended in rowid
        order of the new node). Duplicate uids in ``uids`` count once.
        """

        with self.transaction():
            node_row = self._conn.execute(
                "SELECT node_id FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if node_row is None:
                raise StoreError(f"node not found: {node_id}")

            attached = 0
            seen: set[str] = set()
            for uid in uids:
                if uid in seen:
                    continue
                seen.add(uid)
                record_row = self._conn.execute(
                    "SELECT 1 FROM records WHERE uid = ?", (uid,)
                ).fetchone()
                if record_row is None:
                    raise StoreError(f"record not found: {uid}")

                current = self._conn.execute(
                    "SELECT node_id FROM node_records WHERE uid = ?", (uid,)
                ).fetchone()
                if current is not None:
                    if int(current[0]) == int(node_id):
                        attached += 1
                        continue
                    self._conn.execute(
                        "DELETE FROM node_records WHERE uid = ?", (uid,)
                    )
                self._conn.execute(
                    "INSERT INTO node_records(node_id, uid) VALUES(?, ?)",
                    (node_id, uid),
                )
                attached += 1
            return attached

    def node_records(
        self, node_id: int, *, include_text: bool = False
    ) -> list[dict]:
        """Records directly attached to a node, in attachment (rowid) order."""

        if include_text:
            sql = (
                "SELECT r.uid AS uid, r.label AS label, r.summary AS summary, "
                "r.text AS text FROM node_records nr "
                "JOIN records r ON r.uid = nr.uid "
                "WHERE nr.node_id = ? ORDER BY nr.rowid"
            )
        else:
            sql = (
                "SELECT r.uid AS uid, r.label AS label, r.summary AS summary "
                "FROM node_records nr "
                "JOIN records r ON r.uid = nr.uid "
                "WHERE nr.node_id = ? ORDER BY nr.rowid"
            )
        rows = self._conn.execute(sql, (node_id,)).fetchall()
        return [dict(row) for row in rows]

    def record_node(self, uid: str) -> dict | None:
        row = self._conn.execute(
            f"SELECT {', '.join('n.' + c.strip() for c in _NODE_COLUMNS.split(','))} "
            "FROM node_records nr JOIN nodes n ON n.node_id = nr.node_id "
            "WHERE nr.uid = ?",
            (uid,),
        ).fetchone()
        return _node_dict(row) if row is not None else None

    def path_nodes(self, node_id: int) -> list[dict]:
        """Return nodes from root down to ``node_id``."""

        chain: list[dict] = []
        current_id: int | None = node_id
        visited: set[int] = set()
        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            node = self.get_node(current_id)
            if node is None:
                break
            chain.append(node)
            parent_id = node["parent_id"]
            current_id = int(parent_id) if parent_id is not None else None
        chain.reverse()
        return chain

    def labels_count(self, node_id: int) -> dict[str, int]:
        """Direct-record label counts across the subtree rooted at ``node_id``."""

        rows = self._conn.execute(
            """
            WITH RECURSIVE sub(node_id) AS (
                SELECT node_id FROM nodes WHERE node_id = ?
                UNION ALL
                SELECT n.node_id FROM nodes n
                JOIN sub s ON n.parent_id = s.node_id
            )
            SELECT r.label AS label, COUNT(*) AS cnt
            FROM node_records nr
            JOIN records r ON r.uid = nr.uid
            WHERE nr.node_id IN (SELECT node_id FROM sub)
            GROUP BY r.label
            """,
            (node_id,),
        ).fetchall()
        counts = {label: 0 for label in LABELS}
        for row in rows:
            label = row["label"]
            if label in counts:
                counts[label] = int(row["cnt"])
        return counts

    def subtree_count(self, node_id: int) -> dict:
        """``{"total", "факт", "закон", "умение"}`` for the subtree."""

        counts = self.labels_count(node_id)
        result: dict[str, Any] = {"total": sum(counts.values())}
        result.update(counts)
        return result

    def top_nodes(self) -> list[dict]:
        rows = self._conn.execute(
            f"SELECT {_NODE_COLUMNS} FROM nodes WHERE parent_id IS NULL "
            "ORDER BY node_id"
        ).fetchall()
        return [_node_dict(row) for row in rows]

    # -------------------------------------------------------------------- FTS
    def find_nodes(self, query: str, *, limit: int = 10) -> list[dict]:
        """Full-text search over nodes; empty/invalid queries return ``[]``."""

        expression = _fts_expression(query)
        if not expression or limit <= 0:
            return []
        try:
            rows = self._conn.execute(
                """
                SELECT n.node_id AS node_id,
                       n.title AS title,
                       n.summary AS summary,
                       n.keywords AS keywords,
                       n.path AS path,
                       n.depth AS depth,
                       bm25(nodes_fts) AS rank
                FROM nodes_fts
                JOIN nodes n ON n.node_id = nodes_fts.node_id
                WHERE nodes_fts MATCH ?
                ORDER BY rank, n.node_id
                LIMIT ?
                """,
                (expression, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if _is_fts_syntax_error(exc):
                return []
            raise
        result = []
        for row in rows:
            item = dict(row)
            item["keywords"] = _parse_list(item.get("keywords"))
            result.append(item)
        return result

    def find_records(
        self, query: str, *, limit: int = 10, label: str | None = None
    ) -> list[dict]:
        """Full-text search over records; returns uid/label/summary/rank/node_id."""

        expression = _fts_expression(query)
        if not expression or limit <= 0:
            return []
        sql = """
            SELECT r.uid AS uid,
                   r.label AS label,
                   r.summary AS summary,
                   bm25(records_fts) AS rank,
                   nr.node_id AS node_id
            FROM records_fts
            JOIN records r ON r.uid = records_fts.uid
            LEFT JOIN node_records nr ON nr.uid = r.uid
            WHERE records_fts MATCH ?
        """
        params: list[Any] = [expression]
        if label is not None:
            sql += " AND r.label = ?"
            params.append(label)
        sql += " ORDER BY rank, r.uid LIMIT ?"
        params.append(int(limit))
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            if _is_fts_syntax_error(exc):
                return []
            raise
        return [dict(row) for row in rows]

    def fts_sync_all(self) -> None:
        """Rebuild both FTS tables from the authoritative tables."""

        with self.transaction():
            self._conn.execute("DELETE FROM nodes_fts")
            self._conn.execute("DELETE FROM records_fts")

            node_rows = self._conn.execute(
                "SELECT node_id, title, summary, keywords FROM nodes ORDER BY node_id"
            ).fetchall()
            self._conn.executemany(
                "INSERT INTO nodes_fts(rowid, node_id, title, summary, keywords) "
                "VALUES(?, ?, ?, ?, ?)",
                [
                    (
                        row["node_id"],
                        row["node_id"],
                        row["title"],
                        row["summary"],
                        _keywords_fts(_parse_list(row["keywords"])),
                    )
                    for row in node_rows
                ],
            )

            record_rows = self._conn.execute(
                "SELECT uid, summary, text FROM records ORDER BY rowid"
            ).fetchall()
            self._conn.executemany(
                "INSERT INTO records_fts(uid, summary, text) VALUES(?, ?, ?)",
                [(row["uid"], row["summary"], row["text"]) for row in record_rows],
            )

    # ------------------------------------------------------------------ cache
    def cache_get(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT response FROM llm_cache WHERE prompt_hash = ?", (key,)
        ).fetchone()
        return str(row[0]) if row is not None else None

    def cache_put(self, key: str, response: str, *, model: str = "") -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO llm_cache(prompt_hash, model, response, created_at) "
                "VALUES(?, ?, ?, ?) "
                "ON CONFLICT(prompt_hash) DO UPDATE SET "
                "model = excluded.model, response = excluded.response, "
                "created_at = excluded.created_at",
                (key, model, response, _now()),
            )

    # --------------------------------------------------------------- overview
    def overview(self) -> dict:
        """Database-level statistics for ``stats`` and diagnostics."""

        def _scalar(sql: str, params: Sequence[Any] = ()) -> int:
            row = self._conn.execute(sql, params).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else 0

        labels = {label: 0 for label in LABELS}
        for row in self._conn.execute(
            "SELECT label, COUNT(*) AS cnt FROM records GROUP BY label"
        ):
            if row["label"] in labels:
                labels[row["label"]] = int(row["cnt"])

        root_row = self._conn.execute(
            "SELECT node_id FROM nodes WHERE parent_id IS NULL "
            "ORDER BY node_id LIMIT 1"
        ).fetchone()

        max_depth_row = self._conn.execute(
            "SELECT MAX(depth) AS md FROM nodes"
        ).fetchone()
        max_depth = (
            int(max_depth_row["md"])
            if max_depth_row is not None and max_depth_row["md"] is not None
            else 0
        )

        schema_raw = self.get_meta("schema_version") or str(SCHEMA_VERSION)
        try:
            schema_version = int(schema_raw)
        except ValueError:
            schema_version = SCHEMA_VERSION

        return {
            "records": _scalar("SELECT COUNT(*) FROM records"),
            "occurrences": _scalar("SELECT COUNT(*) FROM occurrences"),
            "journals": _scalar("SELECT COUNT(*) FROM journals"),
            "nodes": _scalar("SELECT COUNT(*) FROM nodes"),
            "leaves": _scalar(
                "SELECT COUNT(*) FROM nodes n WHERE NOT EXISTS "
                "(SELECT 1 FROM nodes c WHERE c.parent_id = n.node_id)"
            ),
            "max_depth": max_depth,
            "unplaced": _scalar(
                "SELECT COUNT(*) FROM records r WHERE NOT EXISTS "
                "(SELECT 1 FROM node_records nr WHERE nr.uid = r.uid)"
            ),
            "labels": labels,
            "root_id": int(root_row[0]) if root_row is not None else None,
            "schema_version": schema_version,
        }

    # ------------------------------------------------------------------ check
    def check(self) -> list[str]:
        """Return a list of invariant violations; ``[]`` means clean."""

        issues: list[str] = []

        node_rows = self._conn.execute(
            "SELECT node_id, parent_id, title, summary, keywords, depth, path, "
            "dirty, created_at FROM nodes ORDER BY node_id"
        ).fetchall()
        nodes = {int(row["node_id"]): dict(row) for row in node_rows}

        if nodes:
            roots = [nid for nid, node in nodes.items() if node["parent_id"] is None]
            if len(roots) == 0:
                issues.append("tree has no root")
            elif len(roots) > 1:
                issues.append(f"tree has {len(roots)} roots: {sorted(roots)}")

        for nid, node in nodes.items():
            parent_id = node["parent_id"]
            if parent_id is None:
                if int(node["depth"]) != 0:
                    issues.append(
                        f"node {nid}: root depth {node['depth']} != 0"
                    )
                if str(node["path"]) != str(nid):
                    issues.append(
                        f"node {nid}: root path {node['path']!r} != {str(nid)!r}"
                    )
            else:
                parent = nodes.get(int(parent_id))
                if parent is None:
                    issues.append(f"node {nid}: broken parent_id {parent_id}")
                    continue
                expected_depth = int(parent["depth"]) + 1
                if int(node["depth"]) != expected_depth:
                    issues.append(
                        f"node {nid}: depth {node['depth']} != expected "
                        f"{expected_depth}"
                    )
                expected_path = f"{parent['path']}/{nid}"
                if str(node["path"]) != expected_path:
                    issues.append(
                        f"node {nid}: path {node['path']!r} != expected "
                        f"{expected_path!r}"
                    )

        # Broken node_records references and duplicate bindings.
        for row in self._conn.execute(
            "SELECT nr.node_id AS node_id, nr.uid AS uid FROM node_records nr "
            "LEFT JOIN nodes n ON n.node_id = nr.node_id "
            "WHERE n.node_id IS NULL ORDER BY nr.node_id, nr.uid"
        ):
            issues.append(
                f"node_records: record {row['uid']} points to missing node "
                f"{row['node_id']}"
            )
        for row in self._conn.execute(
            "SELECT nr.node_id AS node_id, nr.uid AS uid FROM node_records nr "
            "LEFT JOIN records r ON r.uid = nr.uid "
            "WHERE r.uid IS NULL ORDER BY nr.node_id, nr.uid"
        ):
            issues.append(
                f"node_records: node {row['node_id']} points to missing record "
                f"{row['uid']}"
            )
        for row in self._conn.execute(
            "SELECT uid, COUNT(*) AS cnt FROM node_records "
            "GROUP BY uid HAVING COUNT(*) > 1 ORDER BY uid"
        ):
            issues.append(
                f"node_records: duplicate bindings for record {row['uid']} "
                f"({row['cnt']})"
            )

        # Broken occurrences references.
        for row in self._conn.execute(
            "SELECT o.journal_id AS journal_id, o.source_id AS source_id, "
            "o.uid AS uid FROM occurrences o "
            "LEFT JOIN journals j ON j.journal_id = o.journal_id "
            "WHERE j.journal_id IS NULL "
            "ORDER BY o.journal_id, o.source_id"
        ):
            issues.append(
                f"occurrences: ({row['journal_id']}, {row['source_id']}) "
                f"points to missing journal"
            )
        for row in self._conn.execute(
            "SELECT o.journal_id AS journal_id, o.source_id AS source_id, "
            "o.uid AS uid FROM occurrences o "
            "LEFT JOIN records r ON r.uid = o.uid "
            "WHERE r.uid IS NULL "
            "ORDER BY o.journal_id, o.source_id"
        ):
            issues.append(
                f"occurrences: ({row['journal_id']}, {row['source_id']}) "
                f"points to missing record {row['uid']}"
            )

        # Orphan/ghost records: a record with no occurrences that is also not
        # bound to any node is invisible to unplaced_records() and must never
        # pass check() silently. (A record attached to a node is still visible
        # through node_records(); fixture-built trees may bind such records.)
        for row in self._conn.execute(
            "SELECT r.uid AS uid FROM records r "
            "LEFT JOIN occurrences o ON o.uid = r.uid "
            "LEFT JOIN node_records nr ON nr.uid = r.uid "
            "WHERE o.uid IS NULL AND nr.uid IS NULL ORDER BY r.uid"
        ):
            issues.append(
                f"records: record {row['uid']} has no occurrences "
                "(без вхождений)"
            )

        # nodes_fts consistency.
        expected_nodes = {
            nid: (
                node["title"],
                node["summary"],
                _keywords_fts(_parse_list(node["keywords"])),
            )
            for nid, node in nodes.items()
        }
        seen_nodes: dict[Any, int] = {}
        for row in self._conn.execute(
            "SELECT node_id, title, summary, keywords FROM nodes_fts"
        ):
            raw_id = row["node_id"]
            key: Any = raw_id
            try:
                key = int(raw_id)
            except (TypeError, ValueError):
                pass
            seen_nodes[key] = seen_nodes.get(key, 0) + 1
            expected = expected_nodes.get(key)
            if expected is None:
                issues.append(f"nodes_fts: extra row for node {raw_id}")
            elif (
                str(row["title"]),
                str(row["summary"]),
                str(row["keywords"]),
            ) != (
                str(expected[0]),
                str(expected[1]),
                str(expected[2]),
            ):
                issues.append(f"nodes_fts: content mismatch for node {raw_id}")
        for key, count in seen_nodes.items():
            if count > 1:
                issues.append(f"nodes_fts: duplicate rows for node {key} ({count})")
        for nid in sorted(expected_nodes):
            if nid not in seen_nodes:
                issues.append(f"nodes_fts: missing row for node {nid}")

        # records_fts consistency.
        expected_records = {
            row["uid"]: (row["summary"], row["text"])
            for row in self._conn.execute(
                "SELECT uid, summary, text FROM records ORDER BY rowid"
            )
        }
        seen_records: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT uid, summary, text FROM records_fts"
        ):
            uid = str(row["uid"])
            seen_records[uid] = seen_records.get(uid, 0) + 1
            expected = expected_records.get(uid)
            if expected is None:
                issues.append(f"records_fts: extra row for record {uid}")
            elif (str(row["summary"]), str(row["text"])) != (
                str(expected[0]),
                str(expected[1]),
            ):
                issues.append(f"records_fts: content mismatch for record {uid}")
        for uid, count in seen_records.items():
            if count > 1:
                issues.append(
                    f"records_fts: duplicate rows for record {uid} ({count})"
                )
        for uid in sorted(expected_records):
            if uid not in seen_records:
                issues.append(f"records_fts: missing row for record {uid}")

        return issues
