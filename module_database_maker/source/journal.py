"""Append-only journal and resumable state for module_database_maker.

``journal.jsonl`` holds one :class:`~.schema.Record` per line and is only ever
appended to, with ``flush`` + ``os.fsync`` after every record (CONTRACT 6.4).
A truncated trailing line left behind by a crash is skipped on load, and so is
any line that is not valid UTF-8 (never kept with replacement characters); the
id announced by a skipped tail line is not handed out again.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .schema import Record, dedup_key

_ID_RE = re.compile(r"^E(?P<number>\d+)$")
_ID_TEMPLATE = "E{number:06d}"
#: An ``"id": "E000123"`` fragment, used to keep ids monotonic past a broken tail.
_RAW_ID_RE = re.compile(r'"id"\s*:\s*"E(?P<number>\d+)"')


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


class Journal:
    """Append-only JSONL journal with in-memory index and dedup keys."""

    def __init__(self, path: Path, logger: logging.Logger | None = None) -> None:
        self._path = Path(path)
        self._logger = logger or logging.getLogger("dbmaker")
        self._records: list[Record] = []
        self._keys: set[str] = set()
        self._ids: set[str] = set()
        self._next_number = 1
        self._handle: Any = None

    # -- lifecycle ---------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    @property
    def records(self) -> list[Record]:
        return self._records

    def __len__(self) -> int:
        return len(self._records)

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- loading -----------------------------------------------------------

    def load(self) -> None:
        """Index the existing journal, skipping empty and malformed lines.

        The file is decoded strictly line by line: a line with invalid UTF-8 is
        skipped (with a warning) instead of being kept with replacement
        characters, which would poison both the text and its dedup key.  A
        truncated tail is skipped too, but its ``"id"`` is still honoured so the
        next record cannot reuse it.
        """
        self._records = []
        self._keys = set()
        self._ids = set()
        self._next_number = 1

        if not self._path.exists():
            return

        skipped = 0
        damaged_tail: bytes | None = None
        for line_number, raw_line in enumerate(self._path.read_bytes().split(b"\n"), start=1):
            if not raw_line.strip():
                continue
            damaged_tail = None
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                skipped += 1
                damaged_tail = raw_line
                self._logger.warning(
                    "journal: skipping line %d in %s (invalid UTF-8: %s)",
                    line_number,
                    self._path,
                    exc,
                )
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("journal line is not a JSON object")
                record = Record.from_dict(payload)
                if not record.id:
                    raise ValueError("journal line has an empty id")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
                skipped += 1
                damaged_tail = raw_line
                self._logger.warning(
                    "journal: skipping malformed line %d in %s (%s)", line_number, self._path, exc
                )
                continue
            self._records.append(record)
            self._ids.add(record.id)
            self._keys.add(dedup_key(record.summary, record.text))
            match = _ID_RE.match(record.id)
            if match:
                self._next_number = max(self._next_number, int(match.group("number")) + 1)

        if damaged_tail is not None:
            # The last line did not survive; its id (if it got that far) must
            # not be handed out again.
            match = _RAW_ID_RE.search(damaged_tail.decode("utf-8", errors="replace"))
            if match:
                self._next_number = max(self._next_number, int(match.group("number")) + 1)

        if skipped:
            self._logger.warning("journal: %d malformed line(s) skipped in %s", skipped, self._path)

    # -- writing -----------------------------------------------------------

    def next_id(self) -> str:
        """Peek at the id the next appended record will get."""
        return _ID_TEMPLATE.format(number=self._next_number)

    def _ends_with_newline(self) -> bool:
        try:
            with self._path.open("rb") as probe:
                probe.seek(-1, os.SEEK_END)
                return probe.read(1) == b"\n"
        except OSError:  # pragma: no cover - defensive
            return True

    def has_duplicate(self, summary: str, text: str) -> bool:
        return dedup_key(summary, text) in self._keys

    def append(self, record: Record) -> None:
        """Append exactly one line, flushing and fsyncing before returning."""
        if not record.id:
            record.id = self.next_id()

        payload = record.as_dict()
        line = json.dumps(payload, ensure_ascii=False) + "\n"

        if self._handle is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open("a", encoding="utf-8", newline="\n")
            # A crash may have left a truncated last line without a newline.
            # Terminate it so the new record does not merge with the garbage.
            if self._path.stat().st_size > 0 and not self._ends_with_newline():
                self._handle.write("\n")
        self._handle.write(line)
        self._handle.flush()
        os.fsync(self._handle.fileno())

        self._records.append(record)
        self._keys.add(dedup_key(record.summary, record.text))
        if record.id in self._ids:
            self._logger.warning("journal: duplicate record id %s appended to %s", record.id, self._path)
        self._ids.add(record.id)
        match = _ID_RE.match(record.id)
        if match:
            self._next_number = max(self._next_number, int(match.group("number")) + 1)

    def snapshot_json(self, path: Path) -> int:
        """Write the whole journal as a JSON array (readable copy); atomic."""
        text = json.dumps([record.as_dict() for record in self._records], ensure_ascii=False, indent=2) + "\n"
        _atomic_write_text(Path(path), text)
        return len(self._records)


class StateStore:
    """Tiny JSON state file with atomic replacement."""

    @staticmethod
    def load(path: Path) -> dict | None:
        target = Path(path)
        if not target.exists():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logging.getLogger("dbmaker").warning("state: cannot read %s (%s); starting fresh", target, exc)
            return None
        if not isinstance(data, dict):
            logging.getLogger("dbmaker").warning("state: %s is not a JSON object; starting fresh", target)
            return None
        return data

    @staticmethod
    def save(path: Path, state: dict) -> None:
        target = Path(path)
        _atomic_write_text(target, json.dumps(state, ensure_ascii=False, indent=2) + "\n")