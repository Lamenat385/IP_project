"""Merging knowledge-tree databases and adding journals to an existing tree.

See ``CONTRACT.md`` section 3 (``source/kb/merge.py``) for the binding
specification.

The data layer (journals, records, occurrences) is copied in batches and
committed before any tree work.  The whole tree merge -- node matching,
copying/merging subtrees, splitting oversized matched nodes and refreshing
dirty summaries -- runs inside one :meth:`Store.transaction`, so an
:class:`LLMUnavailable` (or any other fatal error) rolls the tree back to its
original state without partial changes.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import build, importer
from .build import SplitStats
from .importer import ImportResult
from .llm import CachedLLM, LLMError, LLMUnavailable
from .prompts import MATCH_SCHEMA, KB_PROMPT_VERSION, match_pairs_prompt
from .schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEAF_CAP,
    DEFAULT_MAX_DEPTH,
    normalize_title,
    title_similarity,
)
from .store import Store, StoreError

__all__ = [
    "AddStats",
    "MergeStats",
    "add_journal",
    "merge_databases",
    "merge_store_into",
]

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "Ты — ассистент по построению семантического дерева знаний. "
    "Отвечай строго одним JSON-объектом по заданной схеме, без пояснений."
)

_MATCH_BATCH = 20
_MATCH_MIN_SIMILARITY = 0.2
_MATCH_MAX_CANDIDATES = 3


# --------------------------------------------------------------------------- #
# Stats dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class MergeStats:
    journals_added: int = 0
    records_added: int = 0
    records_existing: int = 0
    occurrences_added: int = 0
    nodes_matched: int = 0
    nodes_added: int = 0
    records_merged: int = 0
    splits: int = 0
    fallback_splits: int = 0
    refreshed: int = 0


@dataclass
class AddStats:
    imported: ImportResult
    pending: int = 0
    merge: MergeStats | None = None


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _notify(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        try:
            progress(message)
        except Exception:  # noqa: BLE001 - progress callbacks must not break work
            logger.debug("progress callback failed", exc_info=True)


def _as_cached(llm: Any, store: Store) -> Any:
    """Wrap ``llm`` in :class:`CachedLLM` backed by ``store``'s cache."""

    if isinstance(llm, CachedLLM):
        return llm
    return CachedLLM(llm, store.cache_get, store.cache_put)


def _validate_caps(leaf_cap: int, max_depth: int, batch_size: int) -> None:
    if int(leaf_cap) < 1:
        raise ValueError("leaf_cap must be positive")
    if int(max_depth) < 0:
        raise ValueError("max_depth must be non-negative")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")


def _llm_model(llm: Any) -> str:
    """Return the resolved model id of a plain or cached LLM client."""

    model = str(getattr(llm, "model", "") or "")
    if model:
        return model
    inner = getattr(llm, "llm", None)
    if inner is not None:
        return str(getattr(inner, "model", "") or "")
    return ""


def _update_meta(
    store: Store,
    *,
    leaf_cap: int,
    max_depth: int,
    llm: Any,
) -> None:
    """Record the effective build/merge parameters and model in ``meta``."""

    store.set_meta_many(
        {
            "leaf_cap": str(int(leaf_cap)),
            "max_depth": str(int(max_depth)),
            "kb_prompt_version": KB_PROMPT_VERSION,
            "llm_model": _llm_model(llm),
        }
    )


# --------------------------------------------------------------------------- #
# Data merge (journals / records / occurrences)
# --------------------------------------------------------------------------- #


def _merge_data(
    target: Store,
    source: Store,
    stats: MergeStats,
    *,
    batch_size: int,
    progress: Callable[[str], None] | None,
) -> None:
    journals = [
        dict(row)
        for row in source.conn.execute(
            "SELECT * FROM journals ORDER BY journal_id"
        ).fetchall()
    ]
    seen_uids: set[str] = set()

    for src_journal in journals:
        sha = str(src_journal["sha256"])
        existing = target.journal_by_sha(sha)
        new_journal = existing is None
        if existing is None:
            mapped_id = target.begin_journal(
                sha, str(src_journal.get("path") or "")
            )
            stats.journals_added += 1
        else:
            mapped_id = int(existing["journal_id"])

        src_jid = int(src_journal["journal_id"])
        iterator = source.iter_occurrences(src_jid)
        while True:
            batch = list(islice(iterator, batch_size))
            if not batch:
                break
            with target.transaction():
                for occ in batch:
                    uid = str(occ["uid"])
                    if uid not in seen_uids:
                        record = source.record(uid)
                        if record is None:
                            continue
                        inserted = target.insert_record_if_new(
                            uid,
                            str(record["label"]),
                            str(record["summary"]),
                            str(record["text"]),
                        )
                        if inserted:
                            stats.records_added += 1
                        else:
                            stats.records_existing += 1
                        seen_uids.add(uid)

                    inserted_occ = target.insert_occurrence(
                        mapped_id,
                        str(occ["source_id"]),
                        uid,
                        block_id=str(occ.get("block_id") or ""),
                        doc=str(occ.get("doc") or ""),
                        heading_path=list(occ.get("heading_path") or []),
                        char_start=int(occ.get("char_start") or 0),
                        char_end=int(occ.get("char_end") or 0),
                        line_start=int(occ.get("line_start") or 0),
                        line_end=int(occ.get("line_end") or 0),
                        run_id=str(occ.get("run_id") or ""),
                        prompt_version=str(occ.get("prompt_version") or ""),
                        created_at=str(occ.get("created_at") or ""),
                    )
                    if inserted_occ:
                        stats.occurrences_added += 1

        if new_journal or (
            existing is not None and existing.get("status") != "done"
        ):
            target.finish_journal(
                mapped_id,
                records_total=int(src_journal.get("records_total") or 0),
                records_new=int(src_journal.get("records_new") or 0),
                records_dup=int(src_journal.get("records_dup") or 0),
            )
        _notify(progress, f"данные журнала перенесены: {sha[:12]}")


# --------------------------------------------------------------------------- #
# Node matching
# --------------------------------------------------------------------------- #


def match_nodes(
    a_nodes: Sequence[Mapping[str, Any]],
    b_nodes: Sequence[Mapping[str, Any]],
    llm: Any,
    *,
    batch_size: int = _MATCH_BATCH,
    progress: Callable[[str], None] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Match source nodes ``b`` to target nodes ``a``.

    Exact normalized-title matches are resolved deterministically.  Remaining
    candidates with enough token similarity are arbitrated by the LLM in
    batches.  ``LLMUnavailable`` always propagates; any other :class:`LLMError`
    falls back to the deterministic exact-title matches only.
    """

    used_a: set[int] = set()
    used_b: set[int] = set()
    exact_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    by_title: dict[str, list[dict[str, Any]]] = {}
    for a in a_nodes:
        norm = normalize_title(str(a.get("title") or ""))
        by_title.setdefault(norm, []).append(dict(a))

    for b_raw in b_nodes:
        b = dict(b_raw)
        b_id = int(b["node_id"])
        if b_id in used_b:
            continue
        norm = normalize_title(str(b.get("title") or ""))
        chosen: dict[str, Any] | None = None
        for a in by_title.get(norm, ()):
            if int(a["node_id"]) not in used_a:
                chosen = a
                break
        if chosen is not None:
            used_a.add(int(chosen["node_id"]))
            used_b.add(b_id)
            exact_pairs.append((chosen, b))

    remaining_a = [
        dict(a) for a in a_nodes if int(a["node_id"]) not in used_a
    ]
    remaining_b = [
        dict(b) for b in b_nodes if int(b["node_id"]) not in used_b
    ]
    if not remaining_a or not remaining_b:
        return exact_pairs

    candidate_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for b in remaining_b:
        b_title = str(b.get("title") or "")
        b_keywords = list(b.get("keywords") or [])
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for index, a in enumerate(remaining_a):
            similarity = title_similarity(
                str(a.get("title") or ""),
                list(a.get("keywords") or []),
                b_title,
                b_keywords,
            )
            if similarity >= _MATCH_MIN_SIMILARITY:
                scored.append((-float(similarity), index, a))
        scored.sort(key=lambda item: (item[0], item[1]))
        for _negative, _index, a in scored[:_MATCH_MAX_CANDIDATES]:
            candidate_pairs.append((a, b))

    if not candidate_pairs:
        return exact_pairs

    llm_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    step = max(1, int(batch_size))
    try:
        for start in range(0, len(candidate_pairs), step):
            batch = candidate_pairs[start:start + step]
            id_map: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
            prompt_pairs: list[dict[str, Any]] = []
            for index, (a, b) in enumerate(batch, start=1):
                pair_id = f"P{index}"
                id_map[pair_id] = (a, b)
                prompt_pairs.append(
                    {
                        "pair": pair_id,
                        "a_title": str(a.get("title") or ""),
                        "a_summary": str(a.get("summary") or ""),
                        "b_title": str(b.get("title") or ""),
                        "b_summary": str(b.get("summary") or ""),
                    }
                )
            prompt = match_pairs_prompt(prompt_pairs)
            response = llm.chat_json(
                system=_SYSTEM_PROMPT,
                user=prompt,
                schema=MATCH_SCHEMA,
                name="match",
            )
            _notify(progress, f"сопоставление узлов: пар в батче {len(batch)}")
            if not isinstance(response, dict):
                continue
            decisions = response.get("decisions")
            if not isinstance(decisions, list):
                continue
            handled: set[str] = set()
            for decision in decisions:
                if not isinstance(decision, dict):
                    continue
                pair_id = decision.get("pair")
                if (
                    not isinstance(pair_id, str)
                    or pair_id not in id_map
                    or pair_id in handled
                ):
                    continue
                handled.add(pair_id)
                if decision.get("same") is not True:
                    continue
                a, b = id_map[pair_id]
                a_id = int(a["node_id"])
                b_id = int(b["node_id"])
                if a_id in used_a or b_id in used_b:
                    continue
                used_a.add(a_id)
                used_b.add(b_id)
                llm_pairs.append((a, b))
    except LLMUnavailable:
        raise
    except LLMError as exc:
        logger.warning(
            "node matching failed; falling back to exact-title matches: %s",
            exc,
        )
        return exact_pairs

    return exact_pairs + llm_pairs


# --------------------------------------------------------------------------- #
# Tree merge
# --------------------------------------------------------------------------- #


def _attach_new_records(
    target: Store,
    source: Store,
    target_node_id: int,
    source_node_id: int,
    stats: MergeStats,
) -> None:
    uids: list[str] = []
    for record in source.node_records(source_node_id):
        uid = str(record["uid"])
        if target.record_node(uid) is None:
            uids.append(uid)
    if uids:
        attached = target.attach_records(target_node_id, uids)
        stats.records_merged += attached


def _copy_subtree(
    target: Store,
    source: Store,
    source_node: Mapping[str, Any],
    parent_id: int | None,
    stats: MergeStats,
) -> int:
    new_id = target.create_node(
        parent_id=parent_id,
        title=str(source_node.get("title") or ""),
        summary=str(source_node.get("summary") or ""),
        keywords=list(source_node.get("keywords") or []),
        dirty=bool(source_node.get("dirty")),
    )
    stats.nodes_added += 1
    source_id = int(source_node["node_id"])
    _attach_new_records(target, source, new_id, source_id, stats)
    for child in source.children(source_id):
        _copy_subtree(target, source, child, new_id, stats)
    return new_id


def _merge_pair(
    target: Store,
    source: Store,
    a_node: Mapping[str, Any],
    b_node: Mapping[str, Any],
    llm: Any,
    stats: MergeStats,
    split_node_ids: list[int],
    seen_split_ids: set[int],
    progress: Callable[[str], None] | None,
) -> None:
    a_id = int(a_node["node_id"])
    b_id = int(b_node["node_id"])
    stats.nodes_matched += 1
    if a_id not in seen_split_ids:
        seen_split_ids.add(a_id)
        split_node_ids.append(a_id)

    _attach_new_records(target, source, a_id, b_id, stats)

    b_children = source.children(b_id)
    if not b_children:
        return
    a_children = target.children(a_id)
    pairs = match_nodes(a_children, b_children, llm, progress=progress)
    matched_by_b = {int(b["node_id"]): a for a, b in pairs}
    for b_child in b_children:
        b_child_id = int(b_child["node_id"])
        a_child = matched_by_b.get(b_child_id)
        if a_child is None:
            new_id = _copy_subtree(target, source, b_child, a_id, stats)
            if new_id not in seen_split_ids:
                seen_split_ids.add(new_id)
                split_node_ids.append(new_id)
        else:
            _merge_pair(
                target,
                source,
                a_child,
                b_child,
                llm,
                stats,
                split_node_ids,
                seen_split_ids,
                progress,
            )


def _merge_trees(
    target: Store,
    source: Store,
    llm: Any,
    stats: MergeStats,
    *,
    leaf_cap: int,
    max_depth: int,
    batch_size: int,
    progress: Callable[[str], None] | None,
) -> None:
    source_tops = source.top_nodes()
    if not source_tops:
        return

    split_node_ids: list[int] = []
    seen_split_ids: set[int] = set()
    target_tops = target.top_nodes()

    if not target_tops:
        for b_node in source_tops:
            new_id = _copy_subtree(target, source, b_node, None, stats)
            if new_id not in seen_split_ids:
                seen_split_ids.add(new_id)
                split_node_ids.append(new_id)
    elif len(source_tops) == 1 and len(target_tops) == 1:
        # A tree always has exactly one root.  When both sides have a single
        # top node (e.g. the root was renamed), merge them as a matched pair
        # instead of creating a second root.
        _merge_pair(
            target,
            source,
            target_tops[0],
            source_tops[0],
            llm,
            stats,
            split_node_ids,
            seen_split_ids,
            progress,
        )
    else:
        pairs = match_nodes(target_tops, source_tops, llm, progress=progress)
        matched_by_b = {int(b["node_id"]): a for a, b in pairs}
        target_root_id = int(target_tops[0]["node_id"])
        for b_node in source_tops:
            b_id = int(b_node["node_id"])
            a_node = matched_by_b.get(b_id)
            if a_node is None:
                # Never create a second root: unmatched source tops become
                # children of target's single root.
                new_id = _copy_subtree(
                    target, source, b_node, target_root_id, stats
                )
                if new_id not in seen_split_ids:
                    seen_split_ids.add(new_id)
                    split_node_ids.append(new_id)
            else:
                _merge_pair(
                    target,
                    source,
                    a_node,
                    b_node,
                    llm,
                    stats,
                    split_node_ids,
                    seen_split_ids,
                    progress,
                )

    split_stats = SplitStats()
    for node_id in split_node_ids:
        build.split_oversized(
            target,
            llm,
            node_id,
            leaf_cap=leaf_cap,
            max_depth=max_depth,
            batch_size=batch_size,
            stats=split_stats,
        )
    stats.splits += split_stats.splits
    stats.fallback_splits += split_stats.fallback_splits
    stats.refreshed += build.refresh_dirty(target, llm)


# --------------------------------------------------------------------------- #
# Public API: merge_store_into
# --------------------------------------------------------------------------- #


def merge_store_into(
    target: Store,
    source: Store,
    llm: Any,
    *,
    leaf_cap: int = DEFAULT_LEAF_CAP,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> MergeStats:
    """Merge the contents of ``source`` into ``target`` in place."""

    _validate_caps(leaf_cap, max_depth, batch_size)
    stats = MergeStats()

    _merge_data(
        target,
        source,
        stats,
        batch_size=batch_size,
        progress=progress,
    )
    _notify(progress, "данные объединены")

    if not source.top_nodes():
        _update_meta(
            target, leaf_cap=leaf_cap, max_depth=max_depth, llm=llm
        )
        return stats

    with target.transaction():
        _merge_trees(
            target,
            source,
            llm,
            stats,
            leaf_cap=leaf_cap,
            max_depth=max_depth,
            batch_size=batch_size,
            progress=progress,
        )
        _update_meta(
            target, leaf_cap=leaf_cap, max_depth=max_depth, llm=llm
        )
    _notify(progress, "деревья объединены")
    return stats


# --------------------------------------------------------------------------- #
# Public API: merge_databases
# --------------------------------------------------------------------------- #


def merge_databases(
    a_path: Path | str,
    b_path: Path | str,
    out_path: Path | str,
    llm: Any,
    *,
    overwrite: bool = False,
    leaf_cap: int = DEFAULT_LEAF_CAP,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> MergeStats:
    """Merge databases ``a`` and ``b`` into a new database ``out``.

    Inputs are never modified.  The merge is built in a temporary file next to
    ``out`` and atomically moved into place on success.
    """

    a = Path(a_path)
    b = Path(b_path)
    out = Path(out_path)

    a_resolved = a.resolve()
    b_resolved = b.resolve()
    out_resolved = out.resolve()
    if out_resolved == a_resolved or out_resolved == b_resolved:
        raise StoreError("output database must differ from both inputs")
    if out.exists() and not overwrite:
        raise StoreError(f"database already exists: {out}")
    if not a.exists():
        raise StoreError(f"database not found: {a}")
    if not b.exists():
        raise StoreError(f"database not found: {b}")

    out_dir = out.parent if str(out.parent) else Path(".")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=".tmp", dir=str(out_dir)
    )
    os.close(fd)
    tmp = Path(tmp_name)

    target: Store | None = None
    source: Store | None = None
    success = False
    # A read-only WAL connection can create empty ``-wal``/``-shm`` sidecars
    # next to the input database.  Remember which existed before so we can
    # remove only the ones our connection created and leave inputs untouched.
    source_sidecars = {
        suffix: Path(str(b) + suffix).exists() for suffix in ("-wal", "-shm")
    }
    try:
        shutil.copy2(a, tmp)
        # Preserve committed but not yet checkpointed data from A's WAL.
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(a) + suffix)
            if sidecar.exists():
                shutil.copy2(sidecar, Path(str(tmp) + suffix))
        target = Store.open(tmp)
        source = Store.open(b, readonly=True)
        cached = _as_cached(llm, target)
        stats = merge_store_into(
            target,
            source,
            cached,
            leaf_cap=leaf_cap,
            max_depth=max_depth,
            batch_size=batch_size,
            progress=progress,
        )

        source.close()
        source = None
        try:
            target.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:  # noqa: BLE001 - best effort before closing the temp db
            logger.debug("wal checkpoint failed for temp db", exc_info=True)
        target.close()
        target = None
        for suffix in ("-wal", "-shm"):
            leftover = Path(str(tmp) + suffix)
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                logger.debug("failed to remove temp wal file", exc_info=True)

        os.replace(tmp, out)
        success = True
        # Remove stale sidecars of the previous output database only after
        # the atomic replace succeeded, so a failed replace leaves it intact.
        for suffix in ("-wal", "-shm"):
            stale = Path(str(out) + suffix)
            try:
                if stale.exists() or stale.is_symlink():
                    stale.unlink()
            except OSError:
                logger.debug(
                    "failed to remove stale output sidecar", exc_info=True
                )
        return stats
    finally:
        if source is not None:
            source.close()
        if target is not None:
            target.close()
        for suffix, existed in source_sidecars.items():
            if existed:
                continue
            leftover = Path(str(b) + suffix)
            try:
                if leftover.exists() or leftover.is_symlink():
                    leftover.unlink()
            except OSError:
                logger.debug("failed to remove input sidecar", exc_info=True)
        if not success:
            for suffix in ("", "-wal", "-shm"):
                leftover = Path(str(tmp) + suffix)
                try:
                    if leftover.exists() or leftover.is_symlink():
                        leftover.unlink()
                except OSError:
                    logger.debug("failed to remove temp file", exc_info=True)


# --------------------------------------------------------------------------- #
# Public API: add_journal
# --------------------------------------------------------------------------- #


def _copy_pending_to_temp(
    main: Store, temp: Store, pending: Sequence[Mapping[str, Any]]
) -> None:
    pending_by_uid: dict[str, Mapping[str, Any]] = {
        str(record["uid"]): record for record in pending
    }

    with temp.transaction():
        for uid, record in pending_by_uid.items():
            temp.insert_record_if_new(
                uid,
                str(record["label"]),
                str(record["summary"]),
                str(record["text"]),
            )

    occurrences_by_journal: dict[int, list[dict[str, Any]]] = {}
    for uid in pending_by_uid:
        for occ in main.occurrences(uid):
            journal_id = int(occ["journal_id"])
            occurrences_by_journal.setdefault(journal_id, []).append(occ)

    for journal_id in sorted(occurrences_by_journal):
        main_journal = main.journal(journal_id)
        if main_journal is None:
            continue
        sha = str(main_journal["sha256"])
        temp_journal_id = temp.begin_journal(
            sha, str(main_journal.get("path") or "")
        )
        occurrences = occurrences_by_journal[journal_id]
        with temp.transaction():
            for occ in occurrences:
                temp.insert_occurrence(
                    temp_journal_id,
                    str(occ["source_id"]),
                    str(occ["uid"]),
                    block_id=str(occ.get("block_id") or ""),
                    doc=str(occ.get("doc") or ""),
                    heading_path=list(occ.get("heading_path") or []),
                    char_start=int(occ.get("char_start") or 0),
                    char_end=int(occ.get("char_end") or 0),
                    line_start=int(occ.get("line_start") or 0),
                    line_end=int(occ.get("line_end") or 0),
                    run_id=str(occ.get("run_id") or ""),
                    prompt_version=str(occ.get("prompt_version") or ""),
                    created_at=str(occ.get("created_at") or ""),
                )
        unique_uids = {str(occ["uid"]) for occ in occurrences}
        temp.finish_journal(
            temp_journal_id,
            records_total=len(occurrences),
            records_new=len(unique_uids),
            records_dup=len(occurrences) - len(unique_uids),
        )


def add_journal(
    db_path: Path | str,
    journal_path: Path | str,
    llm: Any,
    *,
    leaf_cap: int = DEFAULT_LEAF_CAP,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> AddStats:
    """Import ``journal_path`` into an existing database and place new records."""

    _validate_caps(leaf_cap, max_depth, batch_size)
    store = Store.open(db_path)
    try:
        imported = importer.import_journal(store, journal_path)
        if imported.records_total == 0 and not imported.skipped:
            with store.transaction():
                store.conn.execute(
                    "DELETE FROM journals WHERE journal_id = ?",
                    (imported.journal_id,),
                )
            raise StoreError(f"journal has no records: {journal_path}")
        _notify(
            progress,
            f"журнал импортирован: записей {imported.records_total}, "
            f"новых {imported.records_new}",
        )
        pending = store.unplaced_records()
        if not pending:
            _update_meta(
                store, leaf_cap=leaf_cap, max_depth=max_depth, llm=llm
            )
            return AddStats(imported=imported, pending=0, merge=None)

        cached = _as_cached(llm, store)

        if not store.top_nodes():
            tree = build.build_tree(
                store,
                cached,
                leaf_cap=leaf_cap,
                max_depth=max_depth,
                batch_size=batch_size,
                progress=progress,
            )
            merge_stats = MergeStats(
                nodes_added=tree.nodes_created,
                records_merged=tree.records,
                splits=tree.splits,
                fallback_splits=tree.fallback_splits,
                refreshed=tree.refreshed,
            )
            _update_meta(
                store, leaf_cap=leaf_cap, max_depth=max_depth, llm=cached
            )
            return AddStats(
                imported=imported,
                pending=len(pending),
                merge=merge_stats,
            )

        store_parent = store.path.parent if str(store.path.parent) else Path(".")
        with tempfile.TemporaryDirectory(
            prefix=".kb-add-", dir=str(store_parent)
        ) as temp_dir:
            temp_path = Path(temp_dir) / "temp.sqlite"
            meta = {
                "kb_prompt_version": (
                    store.get_meta("kb_prompt_version", KB_PROMPT_VERSION)
                    or KB_PROMPT_VERSION
                ),
                "llm_model": store.get_meta("llm_model", "") or "",
                "leaf_cap": str(int(leaf_cap)),
                "max_depth": str(int(max_depth)),
            }
            temp_store = Store.create(temp_path, meta=meta)
            try:
                _copy_pending_to_temp(store, temp_store, pending)
                build.build_tree(
                    temp_store,
                    cached,
                    leaf_cap=leaf_cap,
                    max_depth=max_depth,
                    batch_size=batch_size,
                    progress=progress,
                )
                merge_stats = merge_store_into(
                    store,
                    temp_store,
                    cached,
                    leaf_cap=leaf_cap,
                    max_depth=max_depth,
                    batch_size=batch_size,
                    progress=progress,
                )
            finally:
                temp_store.close()

        return AddStats(
            imported=imported,
            pending=len(pending),
            merge=merge_stats,
        )
    finally:
        store.close()
