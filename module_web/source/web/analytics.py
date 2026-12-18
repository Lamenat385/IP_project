"""Read-only analytics and viewer queries for knowledge-tree SQLite databases.

The dashboard never writes to a knowledge DB from this module: every query
runs on an SQLite URI opened with ``mode=ro``.  Graph/tree data is computed in
Python from a handful of grouped SQL queries so it scales to large trees.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import statistics
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .paths import display_path, file_info

LABELS: tuple[str, ...] = ("факт", "закон", "умение")
_QUERY_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_LEAF_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("0", 0, 0),
    ("1–2", 1, 2),
    ("3–5", 3, 5),
    ("6–10", 6, 10),
    ("11–20", 11, 20),
    ("21+", 21, None),
)


class AnalyticsError(RuntimeError):
    """The database is missing, unreadable or not a knowledge-tree DB."""


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _parse_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if not value:
        return []
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return []
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


@contextmanager
def open_readonly(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    if not path.exists() or not path.is_file():
        raise AnalyticsError(f"база данных не найдена: {path}")
    conn: sqlite3.Connection | None = None
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        row = conn.execute(
            "SELECT v FROM meta WHERE k = 'schema_version'"
        ).fetchone()
        if row is None:
            raise AnalyticsError(f"в БД нет schema_version: {path}")
        yield conn
    except sqlite3.Error as exc:
        raise AnalyticsError(f"не удалось прочитать БД {path}: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def quick_overview(db_path: Path | str) -> dict[str, Any]:
    """Cheap counts for database pickers (records/nodes/labels)."""

    with open_readonly(db_path) as conn:
        def scalar(sql: str) -> int:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else 0

        labels = {label: 0 for label in LABELS}
        for row in conn.execute("SELECT label, COUNT(*) AS cnt FROM records GROUP BY label"):
            labels[str(row["label"])] = int(row["cnt"])
        meta_rows = conn.execute("SELECT k, v FROM meta").fetchall()
        meta = {str(row["k"]): str(row["v"]) for row in meta_rows}
        return {
            "records": scalar("SELECT COUNT(*) FROM records"),
            "occurrences": scalar("SELECT COUNT(*) FROM occurrences"),
            "journals": scalar("SELECT COUNT(*) FROM journals"),
            "nodes": scalar("SELECT COUNT(*) FROM nodes"),
            "leaves": scalar(
                "SELECT COUNT(*) FROM nodes n WHERE NOT EXISTS "
                "(SELECT 1 FROM nodes c WHERE c.parent_id = n.node_id)"
            ),
            "max_depth": scalar("SELECT COALESCE(MAX(depth), 0) FROM nodes"),
            "unplaced": scalar(
                "SELECT COUNT(*) FROM records r WHERE NOT EXISTS "
                "(SELECT 1 FROM node_records nr WHERE nr.uid = r.uid)"
            ),
            "labels": labels,
            "schema_version": meta.get("schema_version", ""),
        }


def check_database(db_path: Path | str, *, include_fts: bool = True) -> list[str]:
    """Return invariant violations (mirrors module_database_maker kb.py check)."""

    issues: list[str] = []
    with open_readonly(db_path) as conn:
        node_rows = conn.execute(
            "SELECT node_id, parent_id, title, summary, keywords, depth, path, dirty "
            "FROM nodes ORDER BY node_id"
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
                    issues.append(f"node {nid}: root depth {node['depth']} != 0")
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
                        f"node {nid}: depth {node['depth']} != expected {expected_depth}"
                    )
                expected_path = f"{parent['path']}/{nid}"
                if str(node["path"]) != expected_path:
                    issues.append(
                        f"node {nid}: path {node['path']!r} != expected {expected_path!r}"
                    )

        for row in conn.execute(
            "SELECT nr.node_id AS node_id, nr.uid AS uid FROM node_records nr "
            "LEFT JOIN nodes n ON n.node_id = nr.node_id "
            "WHERE n.node_id IS NULL ORDER BY nr.node_id, nr.uid"
        ):
            issues.append(
                f"node_records: record {row['uid']} points to missing node {row['node_id']}"
            )
        for row in conn.execute(
            "SELECT nr.node_id AS node_id, nr.uid AS uid FROM node_records nr "
            "LEFT JOIN records r ON r.uid = nr.uid "
            "WHERE r.uid IS NULL ORDER BY nr.node_id, nr.uid"
        ):
            issues.append(
                f"node_records: node {row['node_id']} points to missing record {row['uid']}"
            )
        for row in conn.execute(
            "SELECT uid, COUNT(*) AS cnt FROM node_records "
            "GROUP BY uid HAVING COUNT(*) > 1 ORDER BY uid"
        ):
            issues.append(
                f"node_records: duplicate bindings for record {row['uid']} ({row['cnt']})"
            )

        for row in conn.execute(
            "SELECT o.journal_id AS journal_id, o.source_id AS source_id FROM occurrences o "
            "LEFT JOIN journals j ON j.journal_id = o.journal_id "
            "WHERE j.journal_id IS NULL ORDER BY o.journal_id, o.source_id"
        ):
            issues.append(
                f"occurrences: ({row['journal_id']}, {row['source_id']}) points to missing journal"
            )
        for row in conn.execute(
            "SELECT o.journal_id AS journal_id, o.source_id AS source_id, o.uid AS uid "
            "FROM occurrences o LEFT JOIN records r ON r.uid = o.uid "
            "WHERE r.uid IS NULL ORDER BY o.journal_id, o.source_id"
        ):
            issues.append(
                f"occurrences: ({row['journal_id']}, {row['source_id']}) points to missing record {row['uid']}"
            )
        for row in conn.execute(
            "SELECT r.uid AS uid FROM records r "
            "LEFT JOIN occurrences o ON o.uid = r.uid "
            "LEFT JOIN node_records nr ON nr.uid = r.uid "
            "WHERE o.uid IS NULL AND nr.uid IS NULL ORDER BY r.uid"
        ):
            issues.append(
                f"records: record {row['uid']} has no occurrences (без вхождений)"
            )

        if include_fts:
            expected_nodes = {
                nid: (
                    str(node["title"]),
                    str(node["summary"]),
                    " ".join(_parse_list(node["keywords"])),
                )
                for nid, node in nodes.items()
            }
            seen_nodes: dict[Any, int] = {}
            try:
                fts_rows = conn.execute(
                    "SELECT node_id, title, summary, keywords FROM nodes_fts"
                ).fetchall()
            except sqlite3.Error:
                issues.append("nodes_fts: таблица недоступна")
                fts_rows = []
            for row in fts_rows:
                raw_id = row["node_id"]
                try:
                    key: Any = int(raw_id)
                except (TypeError, ValueError):
                    key = raw_id
                seen_nodes[key] = seen_nodes.get(key, 0) + 1
                expected = expected_nodes.get(key)
                if expected is None:
                    issues.append(f"nodes_fts: extra row for node {raw_id}")
                elif (
                    str(row["title"]),
                    str(row["summary"]),
                    str(row["keywords"]),
                ) != expected:
                    issues.append(f"nodes_fts: content mismatch for node {raw_id}")
            for key, count in seen_nodes.items():
                if count > 1:
                    issues.append(f"nodes_fts: duplicate rows for node {key} ({count})")
            for nid in sorted(expected_nodes):
                if nid not in seen_nodes:
                    issues.append(f"nodes_fts: missing row for node {nid}")

            expected_records = {
                str(row["uid"]): (str(row["summary"]), str(row["text"]))
                for row in conn.execute("SELECT uid, summary, text FROM records")
            }
            seen_records: dict[str, int] = {}
            try:
                rec_rows = conn.execute(
                    "SELECT uid, summary, text FROM records_fts"
                ).fetchall()
            except sqlite3.Error:
                issues.append("records_fts: таблица недоступна")
                rec_rows = []
            for row in rec_rows:
                uid = str(row["uid"])
                seen_records[uid] = seen_records.get(uid, 0) + 1
                expected = expected_records.get(uid)
                if expected is None:
                    issues.append(f"records_fts: extra row for record {uid}")
                elif (str(row["summary"]), str(row["text"])) != expected:
                    issues.append(f"records_fts: content mismatch for record {uid}")
            for uid, count in seen_records.items():
                if count > 1:
                    issues.append(f"records_fts: duplicate rows for record {uid} ({count})")
            for uid in sorted(expected_records):
                if uid not in seen_records:
                    issues.append(f"records_fts: missing row for record {uid}")

    return issues


def analyze_database(db_path: Path | str) -> dict[str, Any]:
    path = Path(db_path)
    with open_readonly(path) as conn:
        meta_rows = conn.execute("SELECT k, v FROM meta").fetchall()
        meta = {str(row["k"]): str(row["v"]) for row in meta_rows}

        # --- basic tables -------------------------------------------------
        raw_labels: dict[str, int] = {}
        for row in conn.execute("SELECT label, COUNT(*) AS cnt FROM records GROUP BY label"):
            raw_labels[str(row["label"] or "")] = int(row["cnt"])
        ordered_labels = list(LABELS) + sorted(
            label for label in raw_labels if label not in LABELS
        )
        label_counts = {label: raw_labels.get(label, 0) for label in ordered_labels}
        total_records = sum(label_counts.values())

        counts = {
            "occurrences": int(conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]),
            "journals": int(conn.execute("SELECT COUNT(*) FROM journals").fetchone()[0]),
            "nodes": int(conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]),
            "docs": int(
                conn.execute(
                    "SELECT COUNT(DISTINCT doc) FROM occurrences WHERE doc != ''"
                ).fetchone()[0]
            ),
            "total_text_chars": int(
                conn.execute("SELECT COALESCE(SUM(LENGTH(text)), 0) FROM records").fetchone()[0]
            ),
            "total_summary_chars": int(
                conn.execute("SELECT COALESCE(SUM(LENGTH(summary)), 0) FROM records").fetchone()[0]
            ),
            "duplicate_record_count": int(
                conn.execute(
                    "SELECT COUNT(*) FROM (SELECT uid FROM occurrences GROUP BY uid HAVING COUNT(*) > 1)"
                ).fetchone()[0]
            ),
        }

        # --- nodes and hierarchy -----------------------------------------
        node_rows = conn.execute(
            "SELECT node_id, parent_id, title, summary, keywords, depth, path, dirty, created_at "
            "FROM nodes ORDER BY node_id"
        ).fetchall()
        nodes: dict[int, dict[str, Any]] = {}
        children_map: dict[int | None, list[int]] = defaultdict(list)
        for row in node_rows:
            nid = int(row["node_id"])
            parent = None if row["parent_id"] is None else int(row["parent_id"])
            nodes[nid] = {
                "node_id": nid,
                "parent_id": parent,
                "title": str(row["title"] or ""),
                "summary": str(row["summary"] or ""),
                "keywords": _parse_list(row["keywords"]),
                "depth": int(row["depth"] or 0),
                "path": str(row["path"] or ""),
                "dirty": bool(row["dirty"]),
                "created_at": str(row["created_at"] or ""),
            }
            children_map[parent].append(nid)
        for children in children_map.values():
            children.sort()

        direct: dict[int, dict[str, Any]] = {
            nid: {"total": 0, **{label: 0 for label in ordered_labels}}
            for nid in nodes
        }
        for row in conn.execute(
            "SELECT nr.node_id AS node_id, r.label AS label, COUNT(*) AS cnt "
            "FROM node_records nr JOIN records r ON r.uid = nr.uid "
            "GROUP BY nr.node_id, r.label"
        ):
            nid = int(row["node_id"])
            if nid not in direct:
                continue
            label = str(row["label"] or "")
            count = int(row["cnt"])
            direct[nid]["total"] += count
            direct[nid][label] = direct[nid].get(label, 0) + count

        subtree: dict[int, dict[str, Any]] = {
            nid: {"total": direct[nid]["total"], **{k: v for k, v in direct[nid].items() if k != "total"}}
            for nid in nodes
        }
        for nid in sorted(nodes, key=lambda item: nodes[item]["depth"], reverse=True):
            parent = nodes[nid]["parent_id"]
            if parent in subtree:
                subtree[parent]["total"] += subtree[nid]["total"]
                for label in ordered_labels:
                    subtree[parent][label] += subtree[nid].get(label, 0)
            elif parent is not None:
                # orphan node (broken parent): its counts remain only on itself
                pass

        roots = list(children_map.get(None, []))
        top_ids: list[int]
        if len(roots) == 1 and children_map.get(roots[0]):
            top_ids = list(children_map[roots[0]])
        elif roots:
            top_ids = roots
        else:
            top_ids = []
        top_set = set(top_ids)

        top_of: dict[int, int | None] = {}
        for nid in sorted(nodes, key=lambda item: (nodes[item]["depth"], item)):
            if nid in top_set:
                top_of[nid] = nid
            else:
                parent = nodes[nid]["parent_id"]
                top_of[nid] = top_of.get(parent) if parent is not None else None

        # --- per-top-topic documents (for cross-document detection) -------
        top_docs: dict[int, set[str]] = defaultdict(set)
        for row in conn.execute(
            "SELECT DISTINCT nr.node_id AS node_id, o.doc AS doc "
            "FROM node_records nr JOIN occurrences o ON o.uid = nr.uid "
            "WHERE o.doc != ''"
        ):
            top = top_of.get(int(row["node_id"]))
            if top is not None:
                top_docs[top].add(str(row["doc"]))

        placed_total = sum(subtree[nid]["total"] for nid in top_ids)
        ref_total = placed_total if placed_total else total_records

        node_list: list[dict[str, Any]] = []
        for nid in sorted(nodes):
            node = nodes[nid]
            children = children_map.get(nid, [])
            item = dict(node)
            item["direct"] = direct[nid]
            item["subtree"] = subtree[nid]
            item["children_count"] = len(children)
            item["is_leaf"] = len(children) == 0
            item["top_topic_id"] = top_of.get(nid)
            item["children"] = list(children)
            node_list.append(item)

        # --- top topics ----------------------------------------------------
        top_topics: list[dict[str, Any]] = []
        for nid in top_ids:
            node = nodes[nid]
            sub = subtree[nid]
            docs = sorted(top_docs.get(nid, set()))
            descendant_leaves = 0
            stack = list(children_map.get(nid, []))
            child_topics: list[dict[str, Any]] = []
            for child_id in children_map.get(nid, []):
                child_topics.append(
                    {
                        "node_id": child_id,
                        "title": nodes[child_id]["title"],
                        "total": subtree[child_id]["total"],
                    }
                )
            while stack:
                current = stack.pop()
                children = children_map.get(current, [])
                if not children:
                    descendant_leaves += 1
                else:
                    stack.extend(children)
            top_topics.append(
                {
                    "node_id": nid,
                    "title": node["title"],
                    "summary": node["summary"],
                    "keywords": node["keywords"],
                    "subtree_total": sub["total"],
                    "direct_total": direct[nid]["total"],
                    "labels": {label: sub.get(label, 0) for label in ordered_labels},
                    "share": _round(100.0 * sub["total"] / ref_total, 1) if ref_total else 0.0,
                    "children_count": len(children_map.get(nid, [])),
                    "leaves": descendant_leaves if children_map.get(nid) else (1 if not children else 0),
                    "children": child_topics,
                    "docs_count": len(docs),
                    "docs": docs[:12],
                    "multi_doc": len(docs) > 1,
                }
            )
        top_topics.sort(key=lambda item: (-item["subtree_total"], item["node_id"]))

        # --- layout stats --------------------------------------------------
        leaves = [node for node in nodes.values() if not children_map.get(node["node_id"])]
        internal_nodes = len(nodes) - len(leaves)
        leaf_sizes = sorted(int(direct[node["node_id"]]["total"]) for node in leaves)
        if leaf_sizes:
            median_leaf = float(statistics.median(leaf_sizes))
            avg_leaf = sum(leaf_sizes) / len(leaf_sizes)
            p90_index = max(0, min(len(leaf_sizes) - 1, math.ceil(0.9 * len(leaf_sizes)) - 1))
            p90 = leaf_sizes[p90_index]
        else:
            median_leaf = avg_leaf = 0.0
            p90 = 0

        sorted_leaf_nodes = sorted(
            leaves,
            key=lambda node: (-direct[node["node_id"]]["total"], node["node_id"]),
        )
        leaf_brief = [
            {
                "node_id": node["node_id"],
                "title": node["title"],
                "path": node["path"],
                "total": direct[node["node_id"]]["total"],
                "labels": {
                    label: direct[node["node_id"]].get(label, 0) for label in ordered_labels
                },
            }
            for node in sorted_leaf_nodes
        ]
        leaf_histogram: list[dict[str, Any]] = []
        for bucket_label, low, high in _LEAF_BUCKETS:
            if high is None:
                count = sum(1 for size in leaf_sizes if size >= low)
            else:
                count = sum(1 for size in leaf_sizes if low <= size <= high)
            leaf_histogram.append({"bucket": bucket_label, "count": count})

        max_depth = max((node["depth"] for node in nodes.values()), default=0)
        depth_distribution: list[dict[str, Any]] = []
        for depth_value in range(0, max_depth + 1):
            level_nodes = [node for node in nodes.values() if node["depth"] == depth_value]
            level_leaves = sum(1 for node in level_nodes if not children_map.get(node["node_id"]))
            level_direct = sum(direct[node["node_id"]]["total"] for node in level_nodes)
            level_labels = {
                label: sum(direct[node["node_id"]].get(label, 0) for node in level_nodes)
                for label in ordered_labels
            }
            depth_distribution.append(
                {
                    "depth": depth_value,
                    "nodes": len(level_nodes),
                    "leaves": level_leaves,
                    "direct_records": level_direct,
                    "labels": level_labels,
                }
            )

        # --- concentration -------------------------------------------------
        shares = [item["subtree_total"] / ref_total for item in top_topics if ref_total]
        concentration = {
            "top1": _round(100.0 * sum(shares[:1]), 1),
            "top3": _round(100.0 * sum(shares[:3]), 1),
            "top5": _round(100.0 * sum(shares[:5]), 1),
            "hhi": _round(10000.0 * sum(share * share for share in shares), 0),
        }

        empty_nodes = [
            {
                "node_id": node["node_id"],
                "title": node["title"],
                "path": node["path"],
                "depth": node["depth"],
            }
            for node in sorted(nodes.values(), key=lambda n: (n["depth"], n["node_id"]))
            if subtree[node["node_id"]]["total"] == 0
        ]
        dirty_nodes = [
            {
                "node_id": node["node_id"],
                "title": node["title"],
                "path": node["path"],
                "depth": node["depth"],
                "summary": node["summary"],
            }
            for node in sorted(nodes.values(), key=lambda n: n["node_id"])
            if node["dirty"]
        ]

        unplaced = int(
            conn.execute(
                "SELECT COUNT(*) FROM records r WHERE NOT EXISTS "
                "(SELECT 1 FROM node_records nr WHERE nr.uid = r.uid)"
            ).fetchone()[0]
        )

        # --- journals ------------------------------------------------------
        journals: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT j.journal_id, j.sha256, j.path, j.imported_at, j.records_total, "
            "j.records_new, j.records_dup, j.status, "
            "COUNT(o.source_id) AS occurrences, COUNT(DISTINCT o.doc) AS docs "
            "FROM journals j LEFT JOIN occurrences o ON o.journal_id = j.journal_id "
            "GROUP BY j.journal_id ORDER BY j.journal_id"
        ):
            journals.append(
                {
                    "journal_id": int(row["journal_id"]),
                    "sha256": str(row["sha256"] or ""),
                    "sha256_short": str(row["sha256"] or "")[:12],
                    "path": str(row["path"] or ""),
                    "imported_at": str(row["imported_at"] or ""),
                    "records_total": int(row["records_total"] or 0),
                    "records_new": int(row["records_new"] or 0),
                    "records_dup": int(row["records_dup"] or 0),
                    "status": str(row["status"] or ""),
                    "occurrences": int(row["occurrences"] or 0),
                    "docs": int(row["docs"] or 0),
                }
            )

        # --- documents -----------------------------------------------------
        documents: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT o.doc AS doc, COUNT(*) AS occurrences, COUNT(DISTINCT o.uid) AS records, "
            "COUNT(DISTINCT CASE WHEN r.label = 'факт' THEN o.uid END) AS fact, "
            "COUNT(DISTINCT CASE WHEN r.label = 'закон' THEN o.uid END) AS law, "
            "COUNT(DISTINCT CASE WHEN r.label = 'умение' THEN o.uid END) AS skill, "
            "GROUP_CONCAT(DISTINCT CAST(o.journal_id AS TEXT)) AS journals "
            "FROM occurrences o JOIN records r ON r.uid = o.uid "
            "GROUP BY o.doc ORDER BY occurrences DESC, o.doc"
        ):
            documents.append(
                {
                    "doc": str(row["doc"] or ""),
                    "occurrences": int(row["occurrences"] or 0),
                    "records": int(row["records"] or 0),
                    "labels": {
                        "факт": int(row["fact"] or 0),
                        "закон": int(row["law"] or 0),
                        "умение": int(row["skill"] or 0),
                    },
                    "journals": [
                        int(value)
                        for value in str(row["journals"] or "").split(",")
                        if value.strip().isdigit()
                    ],
                }
            )

        # --- duplicates ----------------------------------------------------
        duplicates: list[dict[str, Any]] = []
        dup_rows = conn.execute(
            "SELECT r.uid AS uid, r.label AS label, r.summary AS summary, "
            "COUNT(o.source_id) AS occurrences, nr.node_id AS node_id, n.title AS node_title "
            "FROM records r JOIN occurrences o ON o.uid = r.uid "
            "LEFT JOIN node_records nr ON nr.uid = r.uid "
            "LEFT JOIN nodes n ON n.node_id = nr.node_id "
            "GROUP BY r.uid HAVING COUNT(o.source_id) > 1 "
            "ORDER BY occurrences DESC, r.uid"
        ).fetchall()
        for row in dup_rows:
            docs = [
                str(doc_row["doc"])
                for doc_row in conn.execute(
                    "SELECT DISTINCT doc FROM occurrences WHERE uid = ? AND doc != '' ORDER BY doc",
                    (row["uid"],),
                )
            ]
            duplicates.append(
                {
                    "uid": str(row["uid"]),
                    "label": str(row["label"] or ""),
                    "summary": str(row["summary"] or ""),
                    "occurrences": int(row["occurrences"] or 0),
                    "docs": docs,
                    "node_id": None if row["node_id"] is None else int(row["node_id"]),
                    "node_title": str(row["node_title"] or ""),
                }
            )

    # Structural checks without a second connection (fast, no FTS scan).
    issues = _structural_issues(nodes, direct, unplaced)
    db_info = file_info(path)

    overview = {
        "records": total_records,
        "occurrences": counts["occurrences"],
        "journals": counts["journals"],
        "nodes": counts["nodes"],
        "leaves": len(leaves),
        "internal_nodes": internal_nodes,
        "max_depth": max_depth,
        "unplaced": unplaced,
        "labels": label_counts,
        "duplicate_records": counts["duplicate_record_count"],
        "empty_nodes": len(empty_nodes),
        "dirty_nodes": len(dirty_nodes),
        "docs": counts["docs"],
        "total_text_chars": counts["total_text_chars"],
        "avg_text_chars": _round(counts["total_text_chars"] / total_records, 1) if total_records else 0.0,
        "avg_summary_chars": _round(counts["total_summary_chars"] / total_records, 1) if total_records else 0.0,
        "root_id": roots[0] if len(roots) == 1 else None,
        "roots": roots,
        "top_topics": len(top_ids),
        "avg_leaf_size": _round(avg_leaf, 2),
        "median_leaf_size": _round(median_leaf, 2),
        "max_leaf_size": leaf_sizes[-1] if leaf_sizes else 0,
        "min_leaf_size": leaf_sizes[0] if leaf_sizes else 0,
        "multi_doc_topics": sum(1 for item in top_topics if item["multi_doc"]),
        "concentration": concentration,
        "schema_version": meta.get("schema_version", ""),
    }

    labels_payload = [
        {
            "label": label,
            "count": label_counts[label],
            "share": _round(100.0 * label_counts[label] / total_records, 1) if total_records else 0.0,
        }
        for label in ordered_labels
    ]

    return {
        "db": {
            "path": str(path),
            "display_path": display_path(path),
            "size": db_info["size"],
            "mtime": db_info["mtime"],
            "schema_version": meta.get("schema_version", ""),
            "meta": meta,
        },
        "overview": overview,
        "labels": labels_payload,
        "top_topics": top_topics,
        "depth_distribution": depth_distribution,
        "leaf_histogram": leaf_histogram,
        "leaf_stats": {
            "count": len(leaves),
            "min": leaf_sizes[0] if leaf_sizes else 0,
            "max": leaf_sizes[-1] if leaf_sizes else 0,
            "avg": _round(avg_leaf, 2),
            "median": _round(median_leaf, 2),
            "p90": p90,
            "empty": sum(1 for size in leaf_sizes if size == 0),
            "top": leaf_brief[:10],
            "bottom": list(reversed(leaf_brief[-10:])),
        },
        "documents": documents,
        "journals": journals,
        "duplicates": duplicates,
        "dirty_nodes": dirty_nodes,
        "empty_nodes": empty_nodes[:50],
        "nodes": node_list,
        "check": {"ok": not issues, "issues": issues},
        "generated_at": _now_iso(),
    }


def _structural_issues(
    nodes: dict[int, dict[str, Any]],
    direct: dict[int, dict[str, Any]],
    unplaced: int,
) -> list[str]:
    issues: list[str] = []
    if nodes:
        roots = [nid for nid, node in nodes.items() if node["parent_id"] is None]
        if not roots:
            issues.append("tree has no root")
        elif len(roots) > 1:
            issues.append(f"tree has {len(roots)} roots: {sorted(roots)}")
    for nid, node in nodes.items():
        parent_id = node["parent_id"]
        if parent_id is None:
            if node["depth"] != 0:
                issues.append(f"node {nid}: root depth {node['depth']} != 0")
            if str(node["path"]) != str(nid):
                issues.append(f"node {nid}: root path {node['path']!r} != {str(nid)!r}")
        else:
            parent = nodes.get(int(parent_id))
            if parent is None:
                issues.append(f"node {nid}: broken parent_id {parent_id}")
                continue
            if node["depth"] != parent["depth"] + 1:
                issues.append(
                    f"node {nid}: depth {node['depth']} != expected {parent['depth'] + 1}"
                )
            expected = f"{parent['path']}/{nid}"
            if node["path"] != expected:
                issues.append(f"node {nid}: path {node['path']!r} != expected {expected!r}")
    if unplaced:
        issues.append(f"records: {unplaced} record(s) are not attached to any node")
    return issues


# --------------------------------------------------------------------------- #
# Search / viewers
# --------------------------------------------------------------------------- #
def _fts_expression(query: str) -> str:
    words: list[str] = []
    seen: set[str] = set()
    for word in _QUERY_TOKEN_RE.findall(query or ""):
        if len(word) < 2 or word in seen:
            continue
        seen.add(word)
        words.append(word)
    return " OR ".join(f'"{word}"*' for word in words)


def search_database(
    db_path: Path | str,
    query: str,
    *,
    limit: int = 20,
    label: str | None = None,
) -> dict[str, Any]:
    expression = _fts_expression(query)
    if not expression or limit <= 0:
        return {"query": query, "nodes": [], "records": []}
    with open_readonly(db_path) as conn:
        try:
            node_rows = conn.execute(
                "SELECT n.node_id, n.parent_id, n.title, n.summary, n.keywords, "
                "n.path, n.depth, bm25(nodes_fts) AS rank "
                "FROM nodes_fts JOIN nodes n ON n.node_id = nodes_fts.node_id "
                "WHERE nodes_fts MATCH ? ORDER BY rank, n.node_id LIMIT ?",
                (expression, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError:
            node_rows = []

        sql = (
            "SELECT r.uid, r.label, r.summary, bm25(records_fts) AS rank, "
            "nr.node_id AS node_id, n.title AS node_title, n.path AS node_path "
            "FROM records_fts JOIN records r ON r.uid = records_fts.uid "
            "LEFT JOIN node_records nr ON nr.uid = r.uid "
            "LEFT JOIN nodes n ON n.node_id = nr.node_id "
            "WHERE records_fts MATCH ?"
        )
        params: list[Any] = [expression]
        if label is not None:
            sql += " AND r.label = ?"
            params.append(label)
        sql += " ORDER BY rank, r.uid LIMIT ?"
        params.append(int(limit))
        try:
            record_rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            record_rows = []

        nodes = []
        for row in node_rows:
            item = dict(row)
            item["keywords"] = _parse_list(item.get("keywords"))
            nodes.append(item)
        records = [
            {
                "uid": str(row["uid"]),
                "label": str(row["label"] or ""),
                "summary": str(row["summary"] or ""),
                "rank": row["rank"],
                "node_id": None if row["node_id"] is None else int(row["node_id"]),
                "node_title": str(row["node_title"] or ""),
                "node_path": str(row["node_path"] or ""),
            }
            for row in record_rows
        ]
    return {"query": query, "nodes": nodes, "records": records}


def _subtree_counts(conn: sqlite3.Connection, node_id: int) -> dict[str, int]:
    counts = {label: 0 for label in LABELS}
    for row in conn.execute(
        "WITH RECURSIVE sub(node_id) AS ("
        " SELECT node_id FROM nodes WHERE node_id = ?"
        " UNION ALL"
        " SELECT n.node_id FROM nodes n JOIN sub s ON n.parent_id = s.node_id"
        ") "
        "SELECT r.label AS label, COUNT(*) AS cnt "
        "FROM node_records nr JOIN records r ON r.uid = nr.uid "
        "WHERE nr.node_id IN (SELECT node_id FROM sub) GROUP BY r.label",
        (node_id,),
    ):
        label = str(row["label"])
        count = int(row["cnt"])
        if label in counts:
            counts[label] = count
        else:
            counts[label] = count
    total = sum(v for k, v in counts.items() if k in LABELS)
    result = {"total": total}
    result.update({label: counts.get(label, 0) for label in LABELS})
    for key, value in counts.items():
        if key not in result:
            result[key] = value
    return result


def node_details(db_path: Path | str, node_id: int, *, limit: int = 200) -> dict[str, Any]:
    with open_readonly(db_path) as conn:
        row = conn.execute(
            "SELECT node_id, parent_id, title, summary, keywords, depth, path, dirty, created_at "
            "FROM nodes WHERE node_id = ?",
            (int(node_id),),
        ).fetchone()
        if row is None:
            raise AnalyticsError(f"узел не найден: {node_id}")
        node = dict(row)
        node["keywords"] = _parse_list(node.get("keywords"))
        node["counts"] = _subtree_counts(conn, int(node_id))

        path: list[dict[str, Any]] = []
        current: int | None = int(node_id)
        seen: set[int] = set()
        while current is not None and current not in seen:
            seen.add(current)
            item = conn.execute(
                "SELECT node_id, parent_id, title FROM nodes WHERE node_id = ?", (current,)
            ).fetchone()
            if item is None:
                break
            path.append({"node_id": int(item["node_id"]), "title": str(item["title"])})
            current = None if item["parent_id"] is None else int(item["parent_id"])
        path.reverse()

        children: list[dict[str, Any]] = []
        for child in conn.execute(
            "SELECT node_id, title, summary, depth, dirty FROM nodes "
            "WHERE parent_id = ? ORDER BY node_id",
            (int(node_id),),
        ):
            child_dict = dict(child)
            child_dict["depth"] = int(child_dict["depth"])
            child_dict["dirty"] = bool(child_dict["dirty"])
            child_dict["node_id"] = int(child_dict["node_id"])
            child_dict["counts"] = _subtree_counts(conn, child_dict["node_id"])
            children.append(child_dict)

        records: list[dict[str, Any]] = []
        for rec in conn.execute(
            "SELECT r.uid, r.label, r.summary, r.text FROM node_records nr "
            "JOIN records r ON r.uid = nr.uid WHERE nr.node_id = ? ORDER BY nr.rowid LIMIT ?",
            (int(node_id), int(limit)),
        ):
            records.append(
                {
                    "uid": str(rec["uid"]),
                    "label": str(rec["label"] or ""),
                    "summary": str(rec["summary"] or ""),
                    "text": str(rec["text"] or ""),
                }
            )
        direct_total = int(
            conn.execute(
                "SELECT COUNT(*) FROM node_records WHERE node_id = ?", (int(node_id),)
            ).fetchone()[0]
        )
    return {
        "node": node,
        "path": path,
        "children": children,
        "records": records,
        "direct_records_total": direct_total,
    }


def record_details(db_path: Path | str, uid: str) -> dict[str, Any]:
    with open_readonly(db_path) as conn:
        row = conn.execute(
            "SELECT uid, label, summary, text FROM records WHERE uid = ?", (str(uid),)
        ).fetchone()
        if row is None:
            raise AnalyticsError(f"запись не найдена: {uid}")
        record = {
            "uid": str(row["uid"]),
            "label": str(row["label"] or ""),
            "summary": str(row["summary"] or ""),
            "text": str(row["text"] or ""),
        }
        node_row = conn.execute(
            "SELECT n.node_id, n.parent_id, n.title, n.summary, n.depth, n.path, n.dirty "
            "FROM node_records nr JOIN nodes n ON n.node_id = nr.node_id WHERE nr.uid = ?",
            (str(uid),),
        ).fetchone()
        node = None
        path: list[dict[str, Any]] = []
        if node_row is not None:
            node = dict(node_row)
            node["node_id"] = int(node["node_id"])
            node["depth"] = int(node["depth"])
            node["dirty"] = bool(node["dirty"])
            current: int | None = int(node_row["node_id"])
            seen: set[int] = set()
            while current is not None and current not in seen:
                seen.add(current)
                item = conn.execute(
                    "SELECT node_id, parent_id, title FROM nodes WHERE node_id = ?", (current,)
                ).fetchone()
                if item is None:
                    break
                path.append({"node_id": int(item["node_id"]), "title": str(item["title"])})
                current = None if item["parent_id"] is None else int(item["parent_id"])
            path.reverse()
        occurrences: list[dict[str, Any]] = []
        for occ in conn.execute(
            "SELECT o.journal_id, o.source_id, o.block_id, o.doc, o.heading_path, "
            "o.char_start, o.char_end, o.line_start, o.line_end, o.run_id, "
            "o.prompt_version, o.created_at, j.path AS journal_path "
            "FROM occurrences o LEFT JOIN journals j ON j.journal_id = o.journal_id "
            "WHERE o.uid = ? ORDER BY o.journal_id, o.source_id",
            (str(uid),),
        ):
            item = dict(occ)
            try:
                item["heading_path"] = json.loads(item.get("heading_path") or "[]")
            except (TypeError, ValueError):
                item["heading_path"] = []
            occurrences.append(item)
    return {
        "record": record,
        "node": node,
        "path": path,
        "occurrences": occurrences,
    }
