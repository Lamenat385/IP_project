"""Streaming JSONL journal importer.

See ``CONTRACT.md`` section 3 (``source/kb/importer.py``) for the contract.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .schema import LABELS, record_uid
from .store import Store

__all__ = ["ImportResult", "file_sha256", "import_journal"]

_REQUIRED_FIELDS = ("id", "label", "summary", "text")
_HASH_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ImportResult:
    journal_id: int
    sha256: str
    path: str
    skipped: bool
    records_total: int
    records_new: int
    records_dup: int


def file_sha256(path: Path | str) -> str:
    """Return the hex sha256 digest of the file at ``path``."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _line_error(line_no: int, message: str) -> ValueError:
    return ValueError(f"line {line_no}: {message}")


def _require_str(obj: Mapping[str, Any], field: str, line_no: int) -> str:
    if field not in obj:
        raise _line_error(line_no, f"missing required field {field!r}")
    value = obj[field]
    if not isinstance(value, str):
        raise _line_error(line_no, f"field {field!r} must be a string")
    return value


def _optional_str(obj: Mapping[str, Any], field: str) -> str:
    value = obj.get(field, "")
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _optional_int(value: Any, field: str, line_no: int) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise _line_error(line_no, f"position.{field} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return 0
        try:
            return int(text)
        except ValueError as exc:
            raise _line_error(
                line_no, f"position.{field} must be an integer"
            ) from exc
    raise _line_error(line_no, f"position.{field} must be an integer")


def _heading_path(value: Any, line_no: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise _line_error(line_no, "position.heading_path must be a list")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise _line_error(
                line_no, "position.heading_path items must be strings"
            )
        result.append(item)
    return result


def _parse_position(obj: Mapping[str, Any], line_no: int) -> dict[str, Any]:
    if "position" not in obj or obj["position"] is None:
        return {
            "doc": "",
            "heading_path": [],
            "char_start": 0,
            "char_end": 0,
            "line_start": 0,
            "line_end": 0,
        }
    position = obj["position"]
    if not isinstance(position, Mapping):
        raise _line_error(line_no, "position must be an object")
    return {
        "doc": _optional_str(position, "doc"),
        "heading_path": _heading_path(position.get("heading_path"), line_no),
        "char_start": _optional_int(position.get("char_start"), "char_start", line_no),
        "char_end": _optional_int(position.get("char_end"), "char_end", line_no),
        "line_start": _optional_int(position.get("line_start"), "line_start", line_no),
        "line_end": _optional_int(position.get("line_end"), "line_end", line_no),
    }


def _parse_record(line: str, line_no: int) -> dict[str, Any]:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise _line_error(line_no, f"invalid JSON: {exc.msg}") from exc
    if not isinstance(obj, dict):
        raise _line_error(line_no, "record must be a JSON object")

    for field in _REQUIRED_FIELDS:
        if field not in obj:
            raise _line_error(line_no, f"missing required field {field!r}")

    source_id = _require_str(obj, "id", line_no)
    label = _require_str(obj, "label", line_no)
    summary = _require_str(obj, "summary", line_no)
    text = _require_str(obj, "text", line_no)
    if label not in LABELS:
        raise _line_error(line_no, f"unknown label {label!r}")

    position = _parse_position(obj, line_no)
    return {
        "source_id": source_id,
        "label": label,
        "summary": summary,
        "text": text,
        "block_id": _optional_str(obj, "block_id"),
        "run_id": _optional_str(obj, "run_id"),
        "prompt_version": _optional_str(obj, "prompt_version"),
        "created_at": _optional_str(obj, "created_at"),
        "doc": position["doc"],
        "heading_path": position["heading_path"],
        "char_start": position["char_start"],
        "char_end": position["char_end"],
        "line_start": position["line_start"],
        "line_end": position["line_end"],
    }


def import_journal(
    store: Store,
    path: Path | str,
    *,
    batch_size: int = 500,
    progress: Callable[[int], None] | None = None,
) -> ImportResult:
    """Import a JSONL journal into ``store`` idempotently.

    History is keyed by the file sha256: a journal already in status ``done``
    is skipped; an interrupted one (``importing``) is reset and re-imported.
    Records are canonicalized by :func:`record_uid`, so identical entries from
    different journals add occurrences instead of duplicate records.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    path_str = str(path)
    sha256 = file_sha256(path)

    existing = store.journal_by_sha(sha256)
    if existing is not None and existing.get("status") == "done":
        total = int(existing["records_total"])
        new = int(existing["records_new"])
        return ImportResult(
            journal_id=int(existing["journal_id"]),
            sha256=sha256,
            path=path_str,
            skipped=True,
            records_total=total,
            records_new=new,
            records_dup=int(existing["records_dup"]),
        )

    journal_id = store.begin_journal(sha256, path_str)

    records_total = 0
    records_new = 0
    batch: list[dict[str, Any]] = []

    def _flush_batch() -> None:
        nonlocal records_total, records_new
        if not batch:
            return
        with store.transaction():
            for parsed in batch:
                uid = record_uid(parsed["text"], parsed["label"])
                inserted = store.insert_record_if_new(
                    uid, parsed["label"], parsed["summary"], parsed["text"]
                )
                occurrence_inserted = store.insert_occurrence(
                    journal_id,
                    parsed["source_id"],
                    uid,
                    block_id=parsed["block_id"],
                    doc=parsed["doc"],
                    heading_path=parsed["heading_path"],
                    char_start=parsed["char_start"],
                    char_end=parsed["char_end"],
                    line_start=parsed["line_start"],
                    line_end=parsed["line_end"],
                    run_id=parsed["run_id"],
                    prompt_version=parsed["prompt_version"],
                    created_at=parsed["created_at"],
                )
                # begin_journal cleared this journal's occurrences, so a
                # conflict can only be a duplicate source_id inside the file.
                if not occurrence_inserted:
                    raise _line_error(
                        int(parsed["_line_no"]),
                        f"duplicate id {parsed['source_id']!r}",
                    )
                records_total += 1
                if inserted:
                    records_new += 1
        batch.clear()
        if progress is not None:
            progress(records_total)

    try:
        with open(path, "r", encoding="utf-8") as handle:
            line_no = 0
            for raw_line in handle:
                line_no += 1
                if not raw_line.strip():
                    continue
                parsed = _parse_record(raw_line, line_no)
                parsed["_line_no"] = line_no
                batch.append(parsed)
                if len(batch) >= batch_size:
                    _flush_batch()

        _flush_batch()

        records_dup = records_total - records_new
        store.finish_journal(
            journal_id,
            records_total=records_total,
            records_new=records_new,
            records_dup=records_dup,
        )
        return ImportResult(
            journal_id=journal_id,
            sha256=sha256,
            path=path_str,
            skipped=False,
            records_total=records_total,
            records_new=records_new,
            records_dup=records_dup,
        )
    except BaseException:
        store.discard_journal(journal_id)
        raise
