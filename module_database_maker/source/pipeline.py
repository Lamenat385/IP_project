"""Sequential extraction pipeline for module_database_maker (CONTRACT 6.8).

One run walks the blocks left to right, sends the window around each block to
the model, validates every returned record, optionally asks for a repair and
appends the accepted records to the JSONL journal.  ``state.json`` is rewritten
after **every** block, so an interrupted run continues at ``next_index`` with
``--resume`` (or starts over with ``--force``).

The journal is never sent to the model: :func:`~.prompts.build_user_prompt`
only ever sees block text (CONTRACT 6.5, TASK 15).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .blocks import (
    build_blocks,
    discover_documents,
    load_blocks,
    save_blocks,
    window_for,
)
from .config import Config
from .journal import Journal, StateStore
from .model import Extractor, ModelError, ModelReply, ModelUnavailable
from .prompts import PROMPT_VERSION
from .schema import Block, ModelRecord, Record, normalize_label
from .validation import (
    E_DUPLICATE,
    E_LABEL,
    E_NOT_GROUNDED,
    E_SUMMARY_EMPTY,
    E_SUMMARY_REFERENCE,
    E_SUMMARY_TOO_LONG,
    E_TEXT_EMPTY,
    E_TEXT_REFERENCE,
    E_TEXT_SHORT,
    Validator,
    ValidationResult,
)

#: ``journal.json`` (readable JSON array) next to ``journal.jsonl``.
SNAPSHOT_NAME = "journal.json"

#: Prefix of the ``data/backup_<ts>/`` folder created by ``--force``.
BACKUP_PREFIX = "backup_"

#: Options that must match for ``--resume`` (CONTRACT 6.8).
RESUME_OPTION_KEYS: tuple[str, ...] = (
    "target_tokens",
    "window",
    "chars_per_token",
    "grounding_min",
    "verify_grounding",
)

#: Validation codes a repair round trip may try to fix.  Structural problems
#: (duplicate record, block id outside the window / not the central one,
#: internal failure) are not the model's fault and must reject immediately:
#: sending them to the model wastes a call and can never make the record valid.
REPAIRABLE_CODES: frozenset[str] = frozenset(
    {
        E_LABEL,
        E_SUMMARY_EMPTY,
        E_SUMMARY_TOO_LONG,
        E_SUMMARY_REFERENCE,
        E_TEXT_EMPTY,
        E_TEXT_SHORT,
        E_TEXT_REFERENCE,
        E_NOT_GROUNDED,
    }
)


def _blocks_digest(blocks: list[Block], meta: dict[str, Any]) -> str:
    """Hash the *content* of the blocks, not the volatile ``blocks.json`` bytes.

    ``blocks.json`` also stores ``created_at``, absolute document paths and the
    splitter options/statistics, which change without changing the blocks.  Only
    the fields that decide how a block is processed (id, doc, heading, offsets,
    text) plus the input hash and the block options enter the digest, so a
    rebuilt-but-identical ``blocks.json`` stays resumable.
    """
    payload = {
        "input_sha256": str(meta.get("input_sha256") or ""),
        "options": meta.get("options") or {},
        "blocks": [
            {
                "id": block.id,
                "doc": block.doc,
                "heading_path": list(getattr(block, "heading_path", ()) or ()),
                "char_start": int(getattr(block, "char_start", 0) or 0),
                "char_end": int(getattr(block, "char_end", 0) or 0),
                "text": block.text,
            }
            for block in blocks
        ],
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string (same shape as the journal)."""
    return datetime.now(timezone.utc).isoformat()


def _unavailable_cause(exc: BaseException) -> ModelUnavailable | None:
    """Find a ``ModelUnavailable`` behind a ``ModelError`` or in its context."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ModelUnavailable):
            return current
        current = current.__cause__ or current.__context__
    return None


def _format_number(value: float) -> str:
    """Render a median as ``1234`` when integral, else ``1234.5``."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


@dataclass
class RunSummary:
    """Counters and timings of one :class:`Pipeline` run (CONTRACT 6.8)."""

    run_id: str
    started: str = field(default_factory=utc_now)
    finished: str = ""
    blocks_total: int = 0
    processed_blocks: int = 0
    empty_blocks: int = 0
    records_accepted: int = 0
    records_repaired: int = 0
    records_rejected: int = 0
    duplicates: int = 0
    errors: int = 0
    labels: dict[str, int] = field(default_factory=dict)
    model_calls: int = 0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    elapsed_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Stable, JSON-friendly view used in logs and events."""
        return {
            "run_id": self.run_id,
            "started": self.started,
            "finished": self.finished,
            "blocks_total": self.blocks_total,
            "processed_blocks": self.processed_blocks,
            "empty_blocks": self.empty_blocks,
            "records_accepted": self.records_accepted,
            "records_repaired": self.records_repaired,
            "records_rejected": self.records_rejected,
            "duplicates": self.duplicates,
            "errors": self.errors,
            "labels": dict(self.labels),
            "model_calls": self.model_calls,
            "prompt_tokens": self.prompt_tokens,
            "eval_tokens": self.eval_tokens,
            "elapsed_s": self.elapsed_s,
        }


class Pipeline:
    """Runs the extract -> validate -> journal loop over ``blocks.json``."""

    def __init__(
        self,
        cfg: Config,
        logger: logging.Logger | None,
        events: Any,
        run_id: str,
    ) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger("dbmaker")
        self.events = events
        self.run_id = run_id

        self.journal = Journal(cfg.journal_file, self.logger)  # type: ignore[arg-type]
        self.validator = Validator(cfg, self.journal)
        self.extractor = Extractor(cfg, self.logger, events)

        self.blocks: list[Block] = []
        self.blocks_sha256: str = ""
        self.input_sha256: str = ""
        self._empty_streak = 0

    # -- infrastructure ---------------------------------------------------

    def _emit(self, event: str, **fields: object) -> None:
        emit = getattr(self.events, "emit", None)
        if not callable(emit):
            return
        try:
            emit(event, **fields)
        except Exception:  # noqa: BLE001 - events must never break a run
            self.logger.debug("event %s could not be emitted", event, exc_info=True)

    def _model_calls(self) -> int:
        return int(getattr(self.extractor, "calls", 0) or 0)

    def _count_call(self, summary: RunSummary, before: int, assumed: int = 1) -> None:
        """Account for one (possibly retried) model call.

        ``Extractor.calls`` is authoritative when present; a failure that
        happened before the request was sent (e.g. prompt building raised
        ``ValueError``) contributes nothing.  ``assumed`` is only used for
        stand-in extractors that do not keep a counter.
        """
        if hasattr(self.extractor, "calls"):
            delta = self._model_calls() - before
            summary.model_calls += max(0, delta)
        else:
            summary.model_calls += max(0, int(assumed))

    def _accumulate_tokens(self, summary: RunSummary, reply: ModelReply) -> None:
        if reply.prompt_tokens:
            summary.prompt_tokens += int(reply.prompt_tokens)
        if reply.eval_tokens:
            summary.eval_tokens += int(reply.eval_tokens)

    def _save_state(self, state: dict[str, Any]) -> None:
        state_file = self.cfg.state_file
        assert state_file is not None
        StateStore.save(state_file, state)

    # -- blocks -----------------------------------------------------------

    @staticmethod
    def _normalized_paths(paths: Any) -> set[str]:
        """Normalized absolute path keys, so spellings/case do not matter."""
        keys: set[str] = set()
        for item in paths or ():
            if item is None:
                continue
            keys.add(Pipeline._path_key(item))
        return keys

    @staticmethod
    def _path_key(path: Any) -> str:
        try:
            return os.path.normcase(os.path.abspath(str(path)))
        except (OSError, TypeError, ValueError):  # pragma: no cover - defensive
            return os.path.normcase(str(path))

    def _blocks_mismatch(self, meta: dict[str, Any]) -> str | None:
        """Short reason why ``blocks.json`` does not match the current inputs.

        ``None`` means the cached blocks are usable.  Two levels are checked:
        the requested ``--input`` paths (``meta["input_paths"]``) and the
        discovered documents, including their raw file digests.  The digest
        check catches an in-place edit of an existing input file, which a
        path-only comparison would silently accept and then resume from stale
        blocks.  Missing metadata means "cannot tell" and keeps hand-written
        fixtures resumable.
        """
        cfg = self.cfg
        stored_paths = meta.get("input_paths")
        if isinstance(stored_paths, (list, tuple)) and stored_paths:
            stored = self._normalized_paths(stored_paths)
            current = self._normalized_paths(cfg.input_paths)
            if stored != current:
                return "the requested --input paths differ"

        documents = meta.get("documents")
        if not isinstance(documents, (list, tuple)):
            return None
        stored_docs = [
            document.get("path")
            for document in documents
            if isinstance(document, dict) and document.get("path")
        ]
        if not stored_docs:
            return None
        # ``discover_documents`` raises ``FileNotFoundError`` for an unusable
        # input path; run.py turns that into exit code 2.
        discovered = discover_documents(cfg.input_paths, cfg.recursive)
        if self._normalized_paths(stored_docs) != self._normalized_paths(discovered):
            return "the set of input files differs"

        stored_sha256: dict[str, str] = {}
        for document in documents:
            if not isinstance(document, dict) or not document.get("path"):
                continue
            digest = str(document.get("sha256") or "")
            stored_sha256[self._path_key(document["path"])] = digest
        if not stored_sha256 or any(not digest for digest in stored_sha256.values()):
            # Older ``blocks.json`` without per-document digests: paths only.
            return None
        for path in discovered:
            try:
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError:
                return f"{path} cannot be read"
            key = self._path_key(path)
            if stored_sha256.get(key) != digest:
                return f"{path} changed since blocks.json was written"
        return None

    def _build_blocks(self, path: Path) -> tuple[list[Block], dict[str, Any]]:
        """Build ``blocks.json`` from ``cfg.input_paths`` and save it."""
        cfg = self.cfg
        self.logger.info("building blocks from %s", [str(item) for item in cfg.input_paths])
        blocks, meta = build_blocks(cfg.input_paths, cfg)
        save_blocks(path, blocks, meta)
        documents = len(meta.get("documents") or [])
        self.logger.info(
            "blocks built: %d block(s), %d document(s) -> %s",
            len(blocks), documents, path,
        )
        self._emit("blocks_built", blocks=len(blocks), documents=documents, path=str(path))
        return blocks, meta

    def _prepare_blocks(self) -> tuple[list[Block], dict[str, Any]]:
        """Build or load ``blocks.json`` and remember both hashes."""
        cfg = self.cfg
        path = cfg.blocks_file
        assert path is not None

        rebuild = bool(cfg.force or cfg.rebuild_blocks or not Path(path).exists())
        if not rebuild:
            blocks, meta = load_blocks(path)
            mismatch = self._blocks_mismatch(meta)
            if mismatch is None:
                self.logger.info("blocks loaded: %d block(s) from %s", len(blocks), path)
                self._emit("blocks_loaded", blocks=len(blocks), path=str(path))
                self.input_sha256 = str(meta.get("input_sha256") or "")
                self.blocks_sha256 = _blocks_digest(blocks, meta)
                return blocks, meta

            if cfg.resume or cfg.retry_failed:
                requested = ", ".join(str(item) for item in cfg.input_paths)
                raise SystemExit(
                    f"cannot resume: {path} was built from different inputs "
                    f"({self._describe_stored_inputs(meta)}) and is now stale "
                    f"({mismatch}); this run asks for {requested}; use "
                    "--rebuild-blocks to rebuild it from these inputs (or "
                    "--force to back the journal up and start over)"
                )

            self.logger.warning(
                "%s was built from different inputs (%s) than the requested %s "
                "and is stale (%s); rebuilding it",
                path,
                self._describe_stored_inputs(meta),
                ", ".join(str(item) for item in cfg.input_paths),
                mismatch,
            )
            self._emit(
                "blocks_stale",
                path=str(path),
                requested=[str(item) for item in cfg.input_paths],
            )
            rebuild = True

        if rebuild:
            blocks, meta = self._build_blocks(path)

        self.input_sha256 = str(meta.get("input_sha256") or "")
        self.blocks_sha256 = _blocks_digest(blocks, meta)
        return blocks, meta

    @staticmethod
    def _describe_stored_inputs(meta: dict[str, Any]) -> str:
        """Short human-readable list of what ``blocks.json`` was built from."""
        stored_paths = meta.get("input_paths")
        if isinstance(stored_paths, (list, tuple)) and stored_paths:
            return ", ".join(str(item) for item in stored_paths)
        names = [
            str(document.get("name") or document.get("path"))
            for document in (meta.get("documents") or [])
            if isinstance(document, dict)
        ]
        return ", ".join(names) or "unknown inputs"

    def _report_dry_run(self, meta: dict[str, Any]) -> None:
        """Print block statistics; no model call, no journal/state write."""
        blocks = self.blocks
        documents = list(meta.get("documents") or [])
        tokens = [int(getattr(block, "tokens_est", 0) or 0) for block in blocks]

        self.logger.info(
            "dry run: %d document(s), %d block(s), data dir %s",
            len(documents), len(blocks), self.cfg.data_dir,
        )
        for document in documents:
            if not isinstance(document, dict):
                continue
            self.logger.info(
                "dry run: document %s: %s chars, %s block(s)",
                document.get("name"), document.get("chars"), document.get("blocks"),
            )

        stats: dict[str, Any] = {
            "documents": len(documents),
            "blocks": len(blocks),
        }
        if tokens:
            median = statistics.median(tokens)
            stats.update(
                tokens_min=min(tokens),
                tokens_median=median,
                tokens_max=max(tokens),
                tokens_total=sum(tokens),
            )
            self.logger.info(
                "dry run: tokens per block min=%d median=%s max=%d total=%d",
                min(tokens), _format_number(float(median)), max(tokens), sum(tokens),
            )
        else:
            self.logger.warning("dry run: blocks file contains no blocks")
        self._emit("dry_run", **stats)

    # -- resume / force ---------------------------------------------------

    def _options_dict(self) -> dict[str, Any]:
        cfg = self.cfg
        return {
            "target_tokens": int(cfg.target_tokens),
            "window": int(cfg.window),
            "chars_per_token": float(cfg.chars_per_token),
            "grounding_min": float(cfg.grounding_min),
            "verify_grounding": bool(cfg.verify_grounding),
        }

    def _blank_state(self) -> dict[str, Any]:
        """Fresh ``state.json`` payload in the CONTRACT 5.3 shape."""
        now = utc_now()
        return {
            "version": 1,
            "run_id": self.run_id,
            "model": self.cfg.model,
            "prompt_version": PROMPT_VERSION,
            "input_sha256": self.input_sha256,
            "blocks_sha256": self.blocks_sha256,
            "options": self._options_dict(),
            "last_block_id": "",
            "next_index": 0,
            "processed": 0,
            "records": 0,
            "failed_blocks": [],
            "finished": False,
            "started_at": now,
            "updated_at": now,
        }

    def _backup_and_reset(self) -> None:
        """Copy journal/state into ``data/backup_<ts>/`` and remove the originals."""
        cfg = self.cfg
        targets = [
            path
            for path in (cfg.journal_file, cfg.state_file)
            if path is not None and Path(path).exists()
        ]
        if not targets:
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = Path(cfg.data_dir) / f"{BACKUP_PREFIX}{stamp}"
        counter = 1
        while backup_dir.exists():
            backup_dir = Path(cfg.data_dir) / f"{BACKUP_PREFIX}{stamp}_{counter}"
            counter += 1
        backup_dir.mkdir(parents=True, exist_ok=True)

        moved: list[str] = []
        for path in targets:
            destination = backup_dir / Path(path).name
            shutil.copy2(path, destination)
            Path(path).unlink()
            moved.append(destination.name)
            self.logger.warning("--force: backed up %s -> %s", path, destination)

        self._emit("force_backup", backup_dir=str(backup_dir), files=moved)

    def _check_compatibility(self, stored: dict[str, Any]) -> None:
        """Raise ``SystemExit`` listing every mismatch found on ``--resume``."""
        expected: dict[str, Any] = {
            "model": self.cfg.model,
            "prompt_version": PROMPT_VERSION,
            "input_sha256": self.input_sha256,
            "blocks_sha256": self.blocks_sha256,
        }
        problems: list[str] = []
        for key, wanted in expected.items():
            found = stored.get(key)
            if found != wanted:
                problems.append(f"{key}: state={found!r}, now={wanted!r}")

        options = stored.get("options")
        if not isinstance(options, dict):
            problems.append(f"options: state={options!r}, now={self._options_dict()!r}")
        else:
            for key in RESUME_OPTION_KEYS:
                wanted = self._options_dict()[key]
                found = options.get(key)
                if found != wanted:
                    problems.append(f"options.{key}: state={found!r}, now={wanted!r}")

        if problems:
            details = "\n".join(f"  - {problem}" for problem in problems)
            raise SystemExit(
                f"cannot resume: {self.cfg.state_file} does not match this run:\n"
                f"{details}\n"
                "use --force to back the journal up and start a new run"
            )

    def _resume_index(self, stored: dict[str, Any], block_count: int) -> int:
        try:
            index = int(stored.get("next_index", 0) or 0)
        except (TypeError, ValueError):
            self.logger.warning("state: next_index is not an integer; starting at 0")
            return 0
        if index < 0:
            self.logger.warning("state: next_index %d is negative; starting at 0", index)
            return 0
        if index > block_count:
            self.logger.warning(
                "state: next_index %d is past the last block (%d); resuming at the end",
                index, block_count,
            )
            return block_count
        return index

    def _check_journal_matches_state(self, stored: dict[str, Any]) -> None:
        """Cross-check ``state["records"]`` and ``last_block_id`` with the journal.

        A state file that claims more records than the journal has means the
        journal was deleted/truncated: resuming would silently skip blocks and
        restart the id sequence, so this is fatal.  The reverse (journal longer
        than state) is legitimate - the process may have crashed between the
        journal append and the state save - and only needs a warning.
        """
        cfg = self.cfg
        journal_records = len(self.journal)
        raw = stored.get("records")
        try:
            stored_records = None if raw is None else int(raw)
        except (TypeError, ValueError):
            stored_records = None
            self.logger.warning("state: records=%r is not an integer; ignoring it", raw)

        if stored_records is not None:
            if stored_records > journal_records:
                raise SystemExit(
                    f"cannot resume: {cfg.journal_file} has {journal_records} "
                    f"record(s) but {cfg.state_file} says {stored_records}; the "
                    "journal is shorter than the state. restore journal.jsonl "
                    "(or use --force to back it up and start a new run)"
                )
            if stored_records < journal_records:
                self.logger.warning(
                    "state records=%d but %s has %d record(s); continuing with the "
                    "real count (a crash between the journal append and the state "
                    "save is legitimate)",
                    stored_records, cfg.journal_file, journal_records,
                )

        last_block_id = str(stored.get("last_block_id") or "")
        try:
            next_index = int(stored.get("next_index", 0) or 0)
        except (TypeError, ValueError):
            next_index = 0
        if last_block_id and next_index > 0:
            known = {
                str(getattr(record, "block_id", "") or "")
                for record in getattr(self.journal, "records", [])
            }
            if last_block_id not in known:
                self.logger.warning(
                    "state last_block_id=%s does not occur in %s; the state may "
                    "belong to a different journal",
                    last_block_id, cfg.journal_file,
                )

    def _prepare_state(self, block_count: int) -> dict[str, Any]:
        """Load journal/state, enforce resume safety and return the live state."""
        cfg = self.cfg

        if cfg.force:
            self._backup_and_reset()

        self.journal.load()
        stored = StateStore.load(cfg.state_file)  # type: ignore[arg-type]
        # ``--retry-failed`` operates on an existing run, so it implies resume:
        # requiring both flags on the command line made a plain retry unusable.
        resume_like = bool(cfg.resume or cfg.retry_failed)

        if not cfg.force and (stored is not None or len(self.journal) > 0):
            if not resume_like:
                where = str(cfg.data_dir)
                raise SystemExit(
                    f"found an existing run in {where}: "
                    f"{len(self.journal)} journal record(s), "
                    f"state {'present' if stored is not None else 'absent'}; "
                    "use --resume to continue it or --force to back it up "
                    "and start a new journal"
                )

        state = self._blank_state()

        if resume_like and not cfg.force:
            if stored is None:
                if len(self.journal) > 0:
                    raise SystemExit(
                        f"cannot resume: {cfg.state_file} is missing while the "
                        f"journal already has {len(self.journal)} record(s); "
                        "use --force to back the journal up and start a new run "
                        "(without state the next block is unknown)"
                    )
                self.logger.info(
                    "--resume: no state and an empty journal; starting a new run"
                )
            else:
                self._check_compatibility(stored)
                self._check_journal_matches_state(stored)
                next_index = self._resume_index(stored, block_count)
                try:
                    processed = int(stored.get("processed", 0) or 0)
                except (TypeError, ValueError):
                    processed = 0
                failed = [str(item) for item in (stored.get("failed_blocks") or [])]
                state["next_index"] = next_index
                state["processed"] = max(processed, next_index)
                state["last_block_id"] = str(stored.get("last_block_id") or "")
                state["failed_blocks"] = failed
                state["started_at"] = str(stored.get("started_at") or state["started_at"])
                self.logger.info(
                    "resume: next_index=%d processed=%d failed_blocks=%d records=%d",
                    next_index, state["processed"], len(failed), len(self.journal),
                )
                self._emit(
                    "resume",
                    next_index=next_index,
                    records=len(self.journal),
                    failed_blocks=len(failed),
                )
        elif cfg.force:
            self.logger.info("--force: starting with an empty journal")
        else:
            self.logger.info("starting a new run (journal records=%d)", len(self.journal))

        state["records"] = len(self.journal)
        return state

    # -- one block --------------------------------------------------------

    def _reject(
        self,
        summary: RunSummary,
        block: Block,
        model_record: ModelRecord,
        result: ValidationResult,
        extra_code: str | None = None,
    ) -> None:
        codes = list(result.codes)
        if extra_code and extra_code not in codes:
            codes.append(extra_code)
        summary.records_rejected += 1
        if E_DUPLICATE in codes:
            summary.duplicates += 1
        self.logger.warning(
            "record rejected: block=%s codes=%s summary=%r",
            block.id, ",".join(codes) or "-", model_record.summary[:80],
        )
        self._emit(
            "record_rejected",
            block_id=block.id,
            codes=codes,
            label=model_record.label,
            summary=model_record.summary[:200],
            text=model_record.text[:200],
        )

    def _accept(
        self,
        summary: RunSummary,
        block: Block,
        model_record: ModelRecord,
        result: ValidationResult,
        repaired: bool,
    ) -> None:
        assert result.ok
        canonical = normalize_label(model_record.label)
        if canonical is None:  # pragma: no cover - validation already rejects it
            self._reject(summary, block, model_record, result, extra_code="E_LABEL")
            return

        record = Record(
            id=self.journal.next_id(),
            label=canonical,
            summary=model_record.summary.strip(),
            text=model_record.text.strip(),
            block_id=block.id,
            position=block.position(),
            run_id=self.run_id,
            prompt_version=PROMPT_VERSION,
            created_at=utc_now(),
        )
        try:
            self.journal.append(record)
        except OSError as exc:  # pragma: no cover - disk failures
            self.logger.error("block %s: cannot append record: %s", block.id, exc)
            summary.errors += 1
            self._emit("record_append_failed", block_id=block.id, error=str(exc))
            return

        summary.records_accepted += 1
        if repaired:
            summary.records_repaired += 1
        summary.labels[canonical] = summary.labels.get(canonical, 0) + 1
        self.logger.info(
            "record %s accepted: label=%s block=%s%s",
            record.id, canonical, block.id, " (repaired)" if repaired else "",
        )
        self._emit(
            "record_accepted",
            id=record.id,
            label=canonical,
            block_id=block.id,
            summary=record.summary,
            repaired=repaired,
        )

    def _repair_once(
        self,
        summary: RunSummary,
        block: Block,
        window: list[Block],
        model_record: ModelRecord,
        result: ValidationResult,
        attempt: int,
    ) -> tuple[ModelRecord, ValidationResult] | None:
        """One repair round trip; ``None`` when the model could not answer."""
        before = self._model_calls()
        try:
            reply = self.extractor.repair(
                window,
                block.id,
                model_record,
                [str(issue) for issue in result.issues],
            )
        except ModelUnavailable:
            raise
        except ModelError as exc:
            unavailable = _unavailable_cause(exc)
            if unavailable is not None:
                raise unavailable from exc
            self._count_call(summary, before)
            self.logger.warning(
                "block %s: repair attempt %d failed: %s", block.id, attempt, exc
            )
            self._emit(
                "repair_failed", block_id=block.id, attempt=attempt, error=str(exc)
            )
            return None

        self._count_call(summary, before)
        self._accumulate_tokens(summary, reply)
        if not reply.records:
            self._emit("repair_failed", block_id=block.id, attempt=attempt, error="empty reply")
            return None

        candidate = reply.records[0]
        new_result = self.validator.validate(candidate, window, block.id)
        self._emit(
            "repair_attempt",
            block_id=block.id,
            attempt=attempt,
            ok=new_result.ok,
            codes=new_result.codes,
        )
        return candidate, new_result

    @staticmethod
    def _repairable(result: ValidationResult) -> bool:
        """Only fixable validation codes may go to the model for repair.

        A duplicate record, a ``block_id`` outside the window or one that is not
        the central block can never be turned into an acceptable record by the
        model: the repair reply could only repeat or contradict the same
        structural problem.  Such records are rejected immediately.
        """
        return all(code in REPAIRABLE_CODES for code in result.codes)

    def _process_block(
        self,
        block: Block,
        window: list[Block],
        summary: RunSummary,
    ) -> tuple[bool, str]:
        """Extract, validate, repair and journal one block.

        Returns ``(failed, error_message)``; ``failed`` means the model could
        not be reached even after retries, so the block goes to
        ``failed_blocks``.
        """
        central = block.id
        before = self._model_calls()
        try:
            reply = self.extractor.extract(window, central)
        except ModelUnavailable:
            raise
        except ModelError as exc:
            unavailable = _unavailable_cause(exc)
            if unavailable is not None:
                raise unavailable from exc
            self._count_call(summary, before)
            self.logger.error("block %s: extraction failed: %s", central, exc)
            self._emit("block_failed", block_id=central, error=str(exc))
            return True, str(exc)
        except ValueError as exc:
            # ``build_user_prompt`` rejects an empty window / a missing central
            # block with ``ValueError``.  That is a data problem, not a model
            # outage: fail this block and keep the run going.  No request was
            # sent, so no model call is counted (``assumed=0``).
            self._count_call(summary, before, assumed=0)
            self.logger.error("block %s: cannot build the prompt: %s", central, exc)
            self._emit("block_failed", block_id=central, error=str(exc))
            return True, str(exc)

        self._count_call(summary, before)
        self._accumulate_tokens(summary, reply)

        attempts = max(0, int(getattr(self.cfg, "repair_attempts", 0) or 0))
        for model_record in reply.records:
            result = self.validator.validate(model_record, window, central)
            repaired = False
            used = 0
            while not result.ok and used < attempts and self._repairable(result):
                used += 1
                outcome = self._repair_once(
                    summary, block, window, model_record, result, used
                )
                if outcome is None:
                    break
                model_record, result = outcome
                if result.ok:
                    repaired = True
                    break
            if result.ok:
                self._accept(summary, block, model_record, result, repaired)
            else:
                self._reject(summary, block, model_record, result)

        # The streak counts *empty replies* only: a reply whose records were all
        # rejected still means the model found something in the text, so it
        # resets the counter.
        if not reply.records:
            summary.empty_blocks += 1
            self._empty_streak += 1
            warn_after = int(getattr(self.cfg, "empty_streak_warn", 5) or 0)
            self._emit(
                "block_empty", block_id=central, empty_streak=self._empty_streak
            )
            if warn_after > 0 and self._empty_streak >= warn_after:
                self.logger.warning(
                    "%d empty block(s) in a row (last: %s); the model returns "
                    "no knowledge for this text",
                    self._empty_streak, central,
                )
            self.logger.info("block %s: empty reply", central)
        else:
            self._empty_streak = 0

        return False, ""

    # -- main loop --------------------------------------------------------

    def _mark_failed(self, state: dict[str, Any], block_id: str) -> None:
        failed = [str(item) for item in (state.get("failed_blocks") or [])]
        if block_id not in failed:
            failed.append(block_id)
        state["failed_blocks"] = failed

    def _unmark_failed(self, state: dict[str, Any], block_id: str) -> None:
        failed = [str(item) for item in (state.get("failed_blocks") or [])]
        if block_id in failed:
            failed.remove(block_id)
        state["failed_blocks"] = failed

    def _process_pending(self, state: dict[str, Any], summary: RunSummary) -> None:
        cfg = self.cfg
        blocks = self.blocks
        retry_mode = bool(cfg.retry_failed)
        try:
            start = int(state.get("next_index", 0) or 0)
        except (TypeError, ValueError):
            start = 0
        failed_ids = {str(item) for item in (state.get("failed_blocks") or [])}

        if not retry_mode and start >= len(blocks) and failed_ids:
            # A previous run reached the end but could not extract these blocks.
            # Do not silently report "nothing to do": retry them automatically.
            self.logger.warning(
                "resume: no pending block(s) left, but %d block(s) were never "
                "extracted (%s); retrying them like --retry-failed",
                len(failed_ids), ", ".join(sorted(failed_ids)),
            )
            retry_mode = True

        if retry_mode:
            indices = [
                index for index, block in enumerate(blocks) if block.id in failed_ids
            ]
            if not indices:
                self.logger.info("--retry-failed: no failed blocks to retry")
        else:
            indices = list(range(start, len(blocks)))

        if cfg.limit is not None and len(indices) > cfg.limit:
            self.logger.info(
                "--limit: %d pending block(s), processing %d", len(indices), cfg.limit
            )
            indices = indices[: cfg.limit]

        if not indices:
            self.logger.info("nothing to do: %d block(s) total, all handled", len(blocks))
            self._emit("no_pending_blocks", blocks_total=len(blocks))
            return

        self.logger.info(
            "processing %d block(s): first=%s last=%s",
            len(indices), blocks[indices[0]].id, blocks[indices[-1]].id,
        )

        for index in indices:
            block = blocks[index]
            window = window_for(blocks, index, cfg.window)
            self._emit(
                "block_start",
                block_id=block.id,
                index=index,
                doc=block.doc,
                window=[item.id for item in window],
            )

            failed, error = self._process_block(block, window, summary)

            if failed:
                self._mark_failed(state, block.id)
                summary.errors += 1
            else:
                self._unmark_failed(state, block.id)

            if retry_mode:
                try:
                    processed = int(state.get("processed", 0) or 0)
                except (TypeError, ValueError):
                    processed = 0
                state["processed"] = processed + 1
            else:
                state["next_index"] = index + 1
                state["processed"] = index + 1

            state["last_block_id"] = block.id
            state["records"] = len(self.journal)
            state["finished"] = False
            state["updated_at"] = utc_now()
            try:
                self._save_state(state)
            except OSError as exc:  # pragma: no cover - disk failures
                self.logger.error("cannot save state after block %s: %s", block.id, exc)
                summary.errors += 1

            summary.processed_blocks += 1
            self._emit(
                "block_done",
                block_id=block.id,
                index=index,
                records=len(self.journal),
                failed=failed,
                error=error or None,
            )

    def _finalize(
        self, state: dict[str, Any], summary: RunSummary, started: float
    ) -> None:
        snapshot_path = Path(self.cfg.data_dir) / SNAPSHOT_NAME
        try:
            count = self.journal.snapshot_json(snapshot_path)
            self.logger.info("journal snapshot: %s (%d record(s))", snapshot_path, count)
            self._emit("journal_snapshot", path=str(snapshot_path), records=count)
        except OSError as exc:  # pragma: no cover - disk failures
            self.logger.error("cannot write journal snapshot %s: %s", snapshot_path, exc)
            summary.errors += 1
            count = len(self.journal)

        state["records"] = count
        state["updated_at"] = utc_now()
        try:
            next_index = int(state.get("next_index", 0) or 0)
        except (TypeError, ValueError):
            next_index = 0
        failed = [str(item) for item in (state.get("failed_blocks") or [])]
        # Reaching the last block is not enough: a block that failed extraction
        # was never extracted, so the run is not finished and --resume must not
        # report "nothing to do" while silently leaving a hole in the journal.
        complete = next_index >= len(self.blocks) and not failed
        if next_index >= len(self.blocks):
            # ``processed`` also counts blocks re-processed by --retry-failed;
            # never let the final flush lower it.
            try:
                processed = int(state.get("processed", 0) or 0)
            except (TypeError, ValueError):
                processed = 0
            state["processed"] = max(processed, next_index)
        state["finished"] = bool(complete)
        if failed:
            self.logger.warning(
                "%d block(s) were never extracted and remain in failed_blocks: %s",
                len(failed), ", ".join(failed),
            )
        if not state["finished"]:
            self.logger.info(
                "state is not finished: next_index=%s of %d block(s), failed_blocks=%d",
                state.get("next_index"), len(self.blocks), len(failed),
            )
        state_file = self.cfg.state_file
        assert state_file is not None
        if (
            not Path(state_file).exists()
            and summary.processed_blocks == 0
            and len(self.journal) == 0
        ):
            # A no-op run must not leave a state file behind that would make
            # the next plain run ask for --resume.
            self.logger.info("nothing was processed: state file left untouched")
        else:
            try:
                self._save_state(state)
            except OSError as exc:  # pragma: no cover - disk failures
                self.logger.error("cannot save final state: %s", exc)
                summary.errors += 1

        summary.finished = utc_now()
        summary.elapsed_s = round(time.perf_counter() - started, 3)
        self.logger.info(
            "run %s finished: blocks=%d processed=%d records=%d accepted=%d "
            "repaired=%d rejected=%d duplicates=%d empty=%d model_calls=%d "
            "errors=%d elapsed=%.2fs",
            self.run_id, summary.blocks_total, summary.processed_blocks, count,
            summary.records_accepted, summary.records_repaired,
            summary.records_rejected, summary.duplicates, summary.empty_blocks,
            summary.model_calls, summary.errors, summary.elapsed_s,
        )
        self._emit("run_end", **summary.as_dict())

    # -- entry point ------------------------------------------------------

    def run(self) -> RunSummary:
        """Execute one run and return its :class:`RunSummary`."""
        started = time.perf_counter()
        summary = RunSummary(run_id=self.run_id)
        self._empty_streak = 0
        self._emit(
            "run_start",
            run_id=self.run_id,
            model=self.cfg.model,
            prompt_version=PROMPT_VERSION,
            resume=bool(self.cfg.resume),
            force=bool(self.cfg.force),
            limit=self.cfg.limit,
            dry_run=bool(self.cfg.dry_run),
        )
        self.logger.info(
            "run %s: model=%s prompt_version=%s window=%d data_dir=%s",
            self.run_id, self.cfg.model, PROMPT_VERSION, self.cfg.window,
            self.cfg.data_dir,
        )

        blocks, meta = self._prepare_blocks()
        self.blocks = blocks
        summary.blocks_total = len(blocks)

        if self.cfg.dry_run:
            self._report_dry_run(meta)
            summary.finished = utc_now()
            summary.elapsed_s = round(time.perf_counter() - started, 3)
            return summary

        # Resolve the model (and auto-fill cfg.model when it is empty) before
        # state is loaded/written or compared on --resume, so the resolved id
        # matches what state.json stores.
        self.extractor.ensure_model()
        state = self._prepare_state(len(blocks))

        try:
            self._process_pending(state, summary)
            self._finalize(state, summary, started)
        finally:
            self.journal.close()
        return summary