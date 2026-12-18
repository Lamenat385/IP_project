"""Semantic tree builder: top-level topics, assignment, splitting, summaries.

See ``CONTRACT.md`` section 3 (``source/kb/build.py``) for the binding
specification.

Error handling rules:

* :class:`LLMUnavailable` is never swallowed — it always propagates.
* Other model failures (:class:`LLMError`, :class:`LLMParseError`) and
  semantically invalid answers are either retried once where the contract
  requires it (assignment, subtopic proposal) or handled by a deterministic
  fallback.  No record is ever lost or attached twice.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .importer import ImportResult, import_journal
from .llm import LLM, CachedLLM, LLMError, LLMUnavailable
from .prompts import (
    ASSIGN_SCHEMA,
    KB_PROMPT_VERSION,
    SUMMARY_SCHEMA,
    TOPICS_SCHEMA,
    assign_prompt,
    propose_topics_prompt,
    summarize_node_prompt,
)
from .schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEAF_CAP,
    DEFAULT_MAX_DEPTH,
    SCHEMA_VERSION,
    normalize_title,
)
from .store import Store, StoreError
from .units import make_units

__all__ = [
    "BuildResult",
    "BuildStats",
    "SplitStats",
    "build_database",
    "build_tree",
    "refresh_dirty",
    "split_oversized",
]

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "Ты — ассистент по построению семантического дерева знаний. "
    "Отвечай строго одним JSON-объектом по заданной схеме, без пояснений."
)

_TOP_SAMPLE_LIMIT = 60
_SPLIT_SAMPLE_LIMIT = 40
_SUBTREE_SAMPLE_LIMIT = 20
_UNIT_TEXT_LIMIT = 500
_RECORD_SNIPPET_LIMIT = 120
_SHORT_SUMMARY_LIMIT = 160
_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")


# --------------------------------------------------------------------------- #
# Stats / result dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class BuildStats:
    records: int = 0
    units: int = 0
    topics: int = 0
    nodes_created: int = 0
    splits: int = 0
    fallback_splits: int = 0
    unresolved: int = 0
    refreshed: int = 0


@dataclass
class BuildResult:
    imports: list[ImportResult]
    tree: BuildStats


@dataclass
class SplitStats:
    nodes_created: int = 0
    splits: int = 0
    fallback_splits: int = 0
    unresolved: int = 0


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _notify(
    progress: Callable[[str], None] | None, message: str
) -> None:
    if progress is not None:
        try:
            progress(message)
        except Exception:  # noqa: BLE001 - progress callbacks must not break builds
            logger.debug("progress callback failed", exc_info=True)


def _stratified(items: Sequence[Any], limit: int) -> list[Any]:
    """Evenly spaced sample of at most ``limit`` items, preserving order."""

    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)
    step = len(items) / float(limit)
    return [items[int(index * step)] for index in range(limit)]


def _record_summaries(records: Sequence[Mapping[str, Any]]) -> list[str]:
    summaries: list[str] = []
    for record in records:
        summary = record.get("summary")
        if isinstance(summary, str) and summary.strip():
            summaries.append(summary.strip())
    return summaries


def _coerce_keywords(value: Any) -> list[str] | None:
    if value is None:
        return []
    if not isinstance(value, list):
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    return [item.strip() for item in value if item.strip()]


def _parse_topics(response: Any) -> list[dict[str, Any]] | None:
    """Validate a ``topics`` answer; ``None`` if semantically invalid."""

    if not isinstance(response, dict):
        return None
    raw = response.get("topics")
    if not isinstance(raw, list) or not raw:
        return None
    result: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            return None
        summary = entry.get("summary", "")
        if summary is None:
            summary = ""
        if not isinstance(summary, str):
            return None
        keywords = _coerce_keywords(entry.get("keywords"))
        if keywords is None:
            return None
        result.append(
            {
                "title": title.strip(),
                "summary": summary.strip(),
                "keywords": keywords,
            }
        )
    return result


def _parse_assignments(response: Any) -> list[tuple[str, str]] | None:
    """Validate an ``assignments`` answer; preserve order for first-wins."""

    if not isinstance(response, dict):
        return None
    raw = response.get("assignments")
    if not isinstance(raw, list) or not raw:
        return None
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        item_id = entry.get("id")
        topic_id = entry.get("topic")
        if not isinstance(item_id, str) or not item_id.strip():
            return None
        if not isinstance(topic_id, str) or not topic_id.strip():
            return None
        pairs.append((item_id.strip(), topic_id.strip()))
    return pairs


def _parse_summary(response: Any) -> tuple[str, list[str]] | None:
    """Validate a node summary answer; ``None`` if semantically invalid."""

    if not isinstance(response, dict):
        return None
    summary = response.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None
    keywords = _coerce_keywords(response.get("keywords"))
    if keywords is None:
        return None
    return summary.strip(), keywords


# --------------------------------------------------------------------------- #
# LLM call wrappers (LLMUnavailable always propagates)
# --------------------------------------------------------------------------- #


def _propose_topics_once(
    llm: Any,
    *,
    samples: Sequence[str],
    min_topics: int,
    max_topics: int,
    context: str,
) -> list[dict[str, Any]] | None:
    prompt = propose_topics_prompt(
        samples,
        min_topics=min_topics,
        max_topics=max_topics,
        context=context,
    )
    try:
        response = llm.chat_json(
            system=_SYSTEM_PROMPT,
            user=prompt,
            schema=TOPICS_SCHEMA,
            name="topics",
        )
    except LLMUnavailable:
        raise
    except LLMError as exc:
        logger.warning("topic proposal failed: %s", exc)
        return None
    topics = _parse_topics(response)
    if topics is None:
        return None
    if not (min_topics <= len(topics) <= max_topics):
        logger.warning(
            "topic proposal returned %d topics (expected %d..%d)",
            len(topics),
            min_topics,
            max_topics,
        )
        return None
    seen_titles: set[str] = set()
    for topic in topics:
        normalized = normalize_title(str(topic.get("title") or ""))
        if not normalized or normalized in seen_titles:
            logger.warning(
                "topic proposal has empty or duplicate title: %r",
                topic.get("title"),
            )
            return None
        seen_titles.add(normalized)
    return topics


def _propose_split_topics(
    llm: Any,
    *,
    samples: Sequence[str],
    context: str,
) -> list[dict[str, Any]] | None:
    """Two attempts (initial + one retry) before the deterministic fallback."""

    for _attempt in range(2):
        topics = _propose_topics_once(
            llm,
            samples=samples,
            min_topics=2,
            max_topics=8,
            context=context,
        )
        if topics:
            return topics
    return None


def _assignments_valid(
    parsed: list[tuple[str, str]] | None,
    batch_ids: set[str],
    offered: set[str],
) -> bool:
    """Whether ``parsed`` covers every item exactly once with known topics."""

    if parsed is None:
        return False
    seen: set[str] = set()
    for item_id, topic_id in parsed:
        if item_id not in batch_ids or item_id in seen:
            return False
        if topic_id not in offered:
            return False
        seen.add(item_id)
    return seen == batch_ids


def _assign_batch(
    llm: Any,
    topics: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], int]:
    """Assign one batch of items to offered topics.

    Returns ``(assignments, unresolved)`` where every item id maps to a valid
    offered topic id (missing/unknown assignments go to the first topic and
    are counted in ``unresolved``).
    """

    first_topic = str(topics[0]["id"])
    offered = {str(topic["id"]) for topic in topics}
    item_ids = [str(item["id"]) for item in items]
    batch_ids = set(item_ids)

    parsed: list[tuple[str, str]] | None = None
    for _attempt in range(2):
        prompt = assign_prompt(topics, items)
        try:
            response = llm.chat_json(
                system=_SYSTEM_PROMPT,
                user=prompt,
                schema=ASSIGN_SCHEMA,
                name="assign",
            )
        except LLMUnavailable:
            raise
        except LLMError as exc:
            logger.warning("assignment batch failed: %s", exc)
            parsed = None
            continue
        parsed = _parse_assignments(response)
        if _assignments_valid(parsed, batch_ids, offered):
            break

    valid: dict[str, str] = {}
    if parsed is not None:
        seen: set[str] = set()
        for item_id, topic_id in parsed:
            if item_id not in batch_ids or item_id in seen:
                continue
            seen.add(item_id)
            if topic_id in offered:
                valid[item_id] = topic_id

    assignments: dict[str, str] = {}
    unresolved = 0
    for item_id in item_ids:
        topic_id = valid.get(item_id)
        if topic_id is None:
            assignments[item_id] = first_topic
            unresolved += 1
        else:
            assignments[item_id] = topic_id
    return assignments, unresolved


def _summarize_from_llm(
    llm: Any,
    title: str,
    *,
    children: Sequence[Mapping[str, Any]],
    samples: Sequence[str],
) -> tuple[str, list[str]] | None:
    prompt = summarize_node_prompt(title, children=children, samples=samples)
    try:
        response = llm.chat_json(
            system=_SYSTEM_PROMPT,
            user=prompt,
            schema=SUMMARY_SCHEMA,
            name="summary",
        )
    except LLMUnavailable:
        raise
    except LLMError as exc:
        logger.warning("node summary failed: %s", exc)
        return None
    return _parse_summary(response)


# --------------------------------------------------------------------------- #
# Assignment item formatting
# --------------------------------------------------------------------------- #


def _unit_assignment_text(unit: Any) -> str:
    heading = str(getattr(unit, "heading", "") or "").strip()
    samples = [
        str(sample).strip()
        for sample in getattr(unit, "samples", ())
        if sample is not None and str(sample).strip()
    ]
    joined = " ".join(samples)
    if heading and joined:
        text = f"{heading} | {joined}"
    elif heading:
        text = heading
    else:
        text = joined
    return text[:_UNIT_TEXT_LIMIT]


def _record_assignment_text(record: Mapping[str, Any]) -> str:
    summary = str(record.get("summary") or "").strip()
    text = str(record.get("text") or "").strip()
    if len(summary) < _SHORT_SUMMARY_LIMIT and text:
        snippet = text[:_RECORD_SNIPPET_LIMIT].strip()
        if snippet and snippet != summary:
            if summary:
                return f"{summary} — {snippet}"
            return snippet
    return summary


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #


def _fallback_chunks(
    store: Store,
    parent_id: int,
    records: Sequence[Mapping[str, Any]],
    leaf_cap: int,
    stats: SplitStats,
) -> None:
    """Deterministically cut records into ``Часть N`` children (dirty)."""

    ordered = list(records)
    chunks = [
        ordered[start:start + leaf_cap]
        for start in range(0, len(ordered), leaf_cap)
    ]
    for index, chunk in enumerate(chunks, start=1):
        child_id = store.create_node(
            parent_id=parent_id,
            title=f"Часть {index}",
            summary="",
            keywords=(),
            dirty=True,
        )
        stats.nodes_created += 1
        store.attach_records(
            child_id, [str(record["uid"]) for record in chunk]
        )
    stats.fallback_splits += 1
    stats.splits += 1


def split_oversized(
    store: Store,
    llm: Any,
    node_id: int,
    *,
    leaf_cap: int = DEFAULT_LEAF_CAP,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    stats: SplitStats | None = None,
) -> SplitStats:
    """Recursively split ``node_id`` while its direct records exceed the cap."""

    if leaf_cap < 1:
        raise ValueError("leaf_cap must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if stats is None:
        stats = SplitStats()

    node = store.get_node(node_id)
    if node is None:
        raise StoreError(f"node not found: {node_id}")

    while True:
        records = store.node_records(node_id, include_text=True)
        if len(records) <= leaf_cap:
            break
        current = store.get_node(node_id)
        if current is None:
            break
        if int(current["depth"]) >= max_depth:
            break

        title = str(current["title"] or "")
        samples = _stratified(_record_summaries(records), _SPLIT_SAMPLE_LIMIT)
        topics = _propose_split_topics(
            llm,
            samples=samples,
            context=f"Подтемы внутри раздела «{title}»",
        )

        if not topics:
            _fallback_chunks(store, node_id, records, leaf_cap, stats)
            break

        children: list[dict[str, Any]] = []
        for topic in topics:
            child_id = store.create_node(
                parent_id=node_id,
                title=topic["title"],
                summary=topic["summary"],
                keywords=topic["keywords"],
                dirty=False,
            )
            children.append(
                {
                    "node_id": child_id,
                    "title": topic["title"],
                    "summary": topic["summary"],
                }
            )

        offered = [
            {
                "id": str(child["node_id"]),
                "title": child["title"],
                "summary": child["summary"],
            }
            for child in children
        ]
        grouped: dict[str, list[str]] = {
            str(child["node_id"]): [] for child in children
        }
        # Records are shown to the model under short local ids (R1, R2, ...):
        # copying 40-char content hashes is where a weaker model loses ids.
        for start in range(0, len(records), batch_size):
            batch_records = records[start:start + batch_size]
            short_to_uid = {
                f"R{index + 1}": str(record["uid"])
                for index, record in enumerate(batch_records)
            }
            batch = [
                {"id": short_id, "text": _record_assignment_text(record)}
                for short_id, record in zip(short_to_uid, batch_records)
            ]
            assignments, unresolved = _assign_batch(llm, offered, batch)
            stats.unresolved += unresolved
            for item in batch:
                grouped[assignments[item["id"]]].append(short_to_uid[item["id"]])

        surviving: list[int] = []
        for child in children:
            child_id = int(child["node_id"])
            uids = grouped[str(child_id)]
            if not uids:
                store.delete_node(child_id)
                continue
            store.attach_records(child_id, uids)
            surviving.append(child_id)
        stats.nodes_created += len(surviving)
        stats.splits += 1

        for child_id in surviving:
            split_oversized(
                store,
                llm,
                child_id,
                leaf_cap=leaf_cap,
                max_depth=max_depth,
                batch_size=batch_size,
                stats=stats,
            )
        # All parent records were moved to children; the loop re-checks and
        # exits with an empty parent.
        break
    return stats


# --------------------------------------------------------------------------- #
# Dirty node summaries
# --------------------------------------------------------------------------- #


def _subtree_record_summaries(
    store: Store, node_id: int, *, limit: int = _SUBTREE_SAMPLE_LIMIT
) -> list[str]:
    result: list[str] = []
    queue: list[int] = [int(node_id)]
    while queue and len(result) < limit:
        current = queue.pop(0)
        for record in store.node_records(current):
            summary = record.get("summary")
            if isinstance(summary, str) and summary.strip():
                result.append(summary.strip())
                if len(result) >= limit:
                    break
        if len(result) >= limit:
            break
        for child in store.children(current):
            queue.append(int(child["node_id"]))
    return result


def _template_keywords(texts: Sequence[str], *, limit: int = 5) -> list[str]:
    seen: set[str] = set()
    keywords: list[str] = []
    for text in texts:
        for token in _WORD_RE.findall(str(text or "")):
            folded = token.casefold().replace("ё", "е")
            if len(folded) < 3 or folded in seen:
                continue
            seen.add(folded)
            keywords.append(token)
            if len(keywords) >= limit:
                return keywords
    return keywords


def _template_summary(
    node: Mapping[str, Any],
    children: Sequence[Mapping[str, Any]],
    samples: Sequence[str],
) -> tuple[str, list[str]]:
    title = str(node.get("title") or "").strip() or "Раздел"
    child_titles = [
        str(child.get("title") or "").strip()
        for child in children
        if str(child.get("title") or "").strip()
    ]
    if child_titles:
        parts = child_titles[:5]
        summary = f"{title}: " + "; ".join(parts)
    elif samples:
        parts = [sample[:100] for sample in samples[:3] if sample]
        summary = f"{title}: " + "; ".join(parts) if parts else title
    else:
        summary = title
    keywords = _template_keywords([title, *child_titles, *samples[:5]])
    if not keywords:
        keywords = [title]
    return summary, keywords


def refresh_dirty(
    store: Store, llm: Any, *, limit: int | None = None
) -> int:
    """Regenerate summaries/keywords of dirty nodes; return processed count."""

    sql = "SELECT node_id FROM nodes WHERE dirty = 1 ORDER BY node_id"
    params: tuple[Any, ...] = ()
    if limit is not None:
        if limit <= 0:
            return 0
        sql += " LIMIT ?"
        params = (int(limit),)
    rows = store.conn.execute(sql, params).fetchall()
    dirty_ids = [int(row[0]) for row in rows]

    processed = 0
    for node_id in dirty_ids:
        node = store.get_node(node_id)
        if node is None:
            continue
        children = store.children(node_id)
        child_refs = [
            {"title": child["title"], "summary": child["summary"]}
            for child in children
        ]
        samples = _subtree_record_summaries(
            store, node_id, limit=_SUBTREE_SAMPLE_LIMIT
        )
        parsed = _summarize_from_llm(
            llm,
            str(node["title"]),
            children=child_refs,
            samples=samples,
        )
        if parsed is None:
            summary, keywords = _template_summary(node, children, samples)
        else:
            summary, keywords = parsed
        store.update_node(
            node_id,
            summary=summary,
            keywords=keywords,
            dirty=False,
        )
        processed += 1
    return processed


# --------------------------------------------------------------------------- #
# Tree building
# --------------------------------------------------------------------------- #


def build_tree(
    store: Store,
    llm: Any,
    *,
    leaf_cap: int = DEFAULT_LEAF_CAP,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> BuildStats:
    """Build the semantic tree from currently unplaced records."""

    if leaf_cap < 1:
        raise ValueError("leaf_cap must be positive")
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if store.top_nodes():
        raise StoreError("tree is not empty; build_tree requires a fresh database")

    records = store.unplaced_records()
    if not records:
        return BuildStats()

    stats = BuildStats(records=len(records))

    root_id = store.create_node(
        parent_id=None,
        title="Корпус",
        summary="",
        keywords=(),
        dirty=True,
    )
    stats.nodes_created += 1
    _notify(progress, "корень создан")

    # 1. Top-level topics.
    samples = _stratified(
        _record_summaries(records), _TOP_SAMPLE_LIMIT
    )
    topics = _propose_topics_once(
        llm,
        samples=samples,
        min_topics=5,
        max_topics=15,
        context="верхний уровень корпуса (весь корпус)",
    )
    top_fallback = not topics
    if top_fallback:
        topics = [{"title": "Общее", "summary": "", "keywords": []}]
        stats.unresolved += 1

    top_nodes: list[tuple[int, dict[str, Any]]] = []
    for topic in topics:
        node_id = store.create_node(
            parent_id=root_id,
            title=topic["title"],
            summary=topic["summary"],
            keywords=topic["keywords"],
            dirty=bool(top_fallback),
        )
        top_nodes.append((node_id, topic))
        stats.nodes_created += 1
    stats.topics = len(top_nodes)
    _notify(progress, f"тем верхнего уровня: {stats.topics}")

    # 2. Units and their assignment to top-level topics.
    units = make_units(records)
    stats.units = len(units)
    items = [
        {"id": unit.unit_id, "text": _unit_assignment_text(unit)}
        for unit in units
    ]
    offered = [
        {
            "id": str(node_id),
            "title": topic["title"],
            "summary": topic["summary"],
        }
        for node_id, topic in top_nodes
    ]
    unit_by_id = {unit.unit_id: unit for unit in units}
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        assignments, unresolved = _assign_batch(llm, offered, batch)
        stats.unresolved += unresolved
        for item in batch:
            node_id = int(assignments[item["id"]])
            unit = unit_by_id[item["id"]]
            store.attach_records(node_id, list(unit.record_uids))
    _notify(progress, "юниты распределены по темам")

    # 3. Split oversized topics recursively.
    split_stats = SplitStats()
    for node_id, _topic in top_nodes:
        split_oversized(
            store,
            llm,
            node_id,
            leaf_cap=leaf_cap,
            max_depth=max_depth,
            batch_size=batch_size,
            stats=split_stats,
        )
    stats.nodes_created += split_stats.nodes_created
    stats.splits += split_stats.splits
    stats.fallback_splits += split_stats.fallback_splits
    stats.unresolved += split_stats.unresolved
    _notify(progress, f"дроблений: {stats.splits}")

    # 3b. Drop proposed top-level topics that received no records at all:
    # an empty branch only misleads an agent walking the tree.
    surviving_topics: list[tuple[int, dict[str, Any]]] = []
    for node_id, topic in top_nodes:
        if int(store.subtree_count(node_id).get("total", 0)) == 0:
            store.delete_node(node_id)
            stats.nodes_created -= 1
        else:
            surviving_topics.append((node_id, topic))
    stats.topics = len(surviving_topics)
    _notify(progress, f"тем верхнего уровня после раскладки: {stats.topics}")

    # 4. Refresh dirty nodes (root, fallback topics/parts).
    stats.refreshed = refresh_dirty(store, llm)
    _notify(progress, f"обновлено сводок: {stats.refreshed}")
    return stats


# --------------------------------------------------------------------------- #
# Database build
# --------------------------------------------------------------------------- #


def _llm_model(llm: Any) -> str:
    """Return the resolved model id of a plain or cached LLM client."""

    model = str(getattr(llm, "model", "") or "")
    if model:
        return model
    inner = getattr(llm, "llm", None)
    if inner is not None:
        return str(getattr(inner, "model", "") or "")
    return ""


def _unlink_quiet(path: Path) -> None:
    try:
        if path.exists() or path.is_symlink():
            path.unlink()
    except OSError:
        logger.debug("failed to remove %s", path, exc_info=True)


def _remove_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        _unlink_quiet(Path(str(path) + suffix))


def _build_tmp_path(path: Path) -> Path:
    parent = path.parent if str(path.parent) else Path(".")
    base = f".{path.name}.{os.getpid()}"
    candidate = parent / f"{base}.tmp"
    counter = 1
    while (
        candidate.exists()
        or Path(str(candidate) + "-wal").exists()
        or Path(str(candidate) + "-shm").exists()
    ):
        candidate = parent / f"{base}.{counter}.tmp"
        counter += 1
    return candidate


def build_database(
    db_path: Path | str,
    journal_paths: Sequence[Path | str],
    llm: LLM,
    *,
    overwrite: bool = False,
    leaf_cap: int = DEFAULT_LEAF_CAP,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> BuildResult:
    """Create a fresh knowledge-tree database and build its tree.

    The database is built in a temporary file next to the target and moved
    into place atomically only after a successful build, so an existing
    target with ``overwrite=True`` is left untouched on any failure.
    """

    path = Path(db_path)
    journals = [Path(journal_path) for journal_path in journal_paths]
    for journal in journals:
        if not journal.exists() or not journal.is_file():
            raise FileNotFoundError(f"journal not found: {journal}")
    if path.exists() and not overwrite:
        raise StoreError(f"database already exists: {path}")

    meta = {
        "schema_version": str(SCHEMA_VERSION),
        "created_at": _now_iso(),
        "kb_prompt_version": KB_PROMPT_VERSION,
        "leaf_cap": str(int(leaf_cap)),
        "max_depth": str(int(max_depth)),
    }
    tmp = _build_tmp_path(path)
    store: Store | None = None
    success = False
    try:
        store = Store.create(tmp, meta=meta)
        imports: list[ImportResult] = []
        for journal in journals:
            imports.append(import_journal(store, journal))
            _notify(progress, f"импортирован журнал: {journal}")

        if store.overview()["records"] == 0:
            raise StoreError("no records imported; database not created")

        cached = CachedLLM(llm, store.cache_get, store.cache_put)
        tree_stats = build_tree(
            store,
            cached,
            leaf_cap=leaf_cap,
            max_depth=max_depth,
            batch_size=batch_size,
            progress=progress,
        )
        model = _llm_model(cached) or _llm_model(llm)
        store.set_meta("llm_model", model)
        try:
            store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:  # noqa: BLE001 - best effort before closing the temp db
            logger.debug("wal checkpoint failed for temp db", exc_info=True)
        store.close()
        store = None
        _remove_sidecars(tmp)
        os.replace(tmp, path)
        success = True
        _remove_sidecars(path)
        return BuildResult(imports=imports, tree=tree_stats)
    finally:
        if store is not None:
            store.close()
        if not success:
            _unlink_quiet(tmp)
            _remove_sidecars(tmp)
