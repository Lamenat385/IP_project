"""Read-only access to a knowledge-tree SQLite database.

The module talks to the database produced by ``module_database_maker``
(``kb.py``) directly through the documented schema (see
``module_database_maker/KB_CONTRACT.md``): ``meta``, ``nodes``, ``records``,
``node_records``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

#: Schema version written by ``module_database_maker`` (``kb.py``).
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1"})


class KnowledgeDBError(RuntimeError):
    """The knowledge-tree database is missing, unreadable or incompatible."""


def _parse_keywords(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if not value:
        return []
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return []
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return []


def _node_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "node_id": int(row["node_id"]),
        "parent_id": None if row["parent_id"] is None else int(row["parent_id"]),
        "title": str(row["title"] or ""),
        "summary": str(row["summary"] or ""),
        "keywords": _parse_keywords(row["keywords"]),
        "depth": int(row["depth"] or 0),
        "path": str(row["path"] or ""),
        "dirty": bool(row["dirty"]),
    }


_NODE_COLUMNS = "node_id, parent_id, title, summary, keywords, depth, path, dirty"


class KnowledgeDB:
    """Read-only handle to a knowledge-tree database."""

    def __init__(self, path: Path, conn: sqlite3.Connection) -> None:
        self.path = path
        self._conn = conn

    # ------------------------------------------------------------------ setup
    @classmethod
    def open(cls, path: Path | str) -> "KnowledgeDB":
        db_path = Path(path)
        if not db_path.exists():
            raise KnowledgeDBError(f"database not found: {db_path}")

        conn: sqlite3.Connection | None = None
        try:
            uri = db_path.resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            row = conn.execute(
                "SELECT v FROM meta WHERE k = 'schema_version'"
            ).fetchone()
            if row is None:
                raise KnowledgeDBError(
                    f"missing schema_version in knowledge database {db_path}"
                )
            version = str(row["v"])
            if version not in SUPPORTED_SCHEMA_VERSIONS:
                raise KnowledgeDBError(
                    f"unsupported schema_version {version!r} in {db_path} "
                    f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})"
                )
        except KnowledgeDBError:
            if conn is not None:
                conn.close()
            raise
        except sqlite3.Error as exc:
            if conn is not None:
                conn.close()
            raise KnowledgeDBError(
                f"not a knowledge-tree database {db_path}: {exc}"
            ) from exc
        return cls(db_path, conn)

    def close(self) -> None:
        """Close the connection (idempotent)."""

        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "KnowledgeDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ nodes
    def top_nodes(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            f"SELECT {_NODE_COLUMNS} FROM nodes WHERE parent_id IS NULL "
            "ORDER BY node_id"
        ).fetchall()
        return [_node_dict(row) for row in rows]

    def get_node(self, node_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            f"SELECT {_NODE_COLUMNS} FROM nodes WHERE node_id = ?", (int(node_id),)
        ).fetchone()
        return None if row is None else _node_dict(row)

    def children(self, node_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            f"SELECT {_NODE_COLUMNS} FROM nodes WHERE parent_id = ? "
            "ORDER BY node_id",
            (int(node_id),),
        ).fetchall()
        return [_node_dict(row) for row in rows]

    def path_nodes(self, node_id: int) -> list[dict[str, Any]]:
        """Return the chain ``root .. node`` (empty when the node is missing)."""

        chain: list[dict[str, Any]] = []
        current: int | None = int(node_id)
        seen: set[int] = set()
        while current is not None and current not in seen:
            seen.add(current)
            node = self.get_node(current)
            if node is None:
                break
            chain.append(node)
            current = node["parent_id"]
        chain.reverse()
        return chain

    # ---------------------------------------------------------------- records
    def records(self, node_id: int) -> list[dict[str, Any]]:
        """Direct records attached to the node, in attachment order."""

        rows = self._conn.execute(
            """
            SELECT r.uid AS uid, r.label AS label, r.summary AS summary,
                   r.text AS text
            FROM node_records nr
            JOIN records r ON r.uid = nr.uid
            WHERE nr.node_id = ?
            ORDER BY nr.rowid
            """,
            (int(node_id),),
        ).fetchall()
        return [
            {
                "uid": str(row["uid"]),
                "label": str(row["label"] or ""),
                "summary": str(row["summary"] or ""),
                "text": str(row["text"] or ""),
            }
            for row in rows
        ]

    def subtree_count(self, node_id: int) -> int:
        """Number of records attached to the node or any of its descendants."""

        node = self.get_node(node_id)
        if node is None:
            return 0
        prefix = node["path"] + "/%"
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM node_records nr
            JOIN nodes n ON n.node_id = nr.node_id
            WHERE n.node_id = ? OR n.path LIKE ?
            """,
            (int(node_id), prefix),
        ).fetchone()
        return int(row["cnt"] if row is not None else 0)
