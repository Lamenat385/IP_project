"""Shared data structures for module_database_maker.

This module is the contract between the block splitter, the extraction layer,
the journal and the pipeline. It must stay free of imports from other modules
of this project (stdlib only) so every layer can be tested in isolation.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

#: The only three labels allowed.  The customer merged the former
#: ``численный факт`` into ``факт`` (2026-12-02): any knowledge, including a
#: numeric value with its unit and conditions, is ``факт``.  ``закон`` =
#: rules/laws/regularities/causal links/formulas, ``умение`` = a skill.
LABELS: tuple[str, ...] = ("факт", "закон", "умение")
LABEL_SET: frozenset[str] = frozenset(LABELS)

_WS_RE = re.compile(r"\s+", re.UNICODE)
_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize_label(value: str) -> str | None:
    """Return the canonical label or ``None`` when the value is not allowed.

    Only typographic noise is removed (case, ``ё``, whitespace).  Synonyms are
    intentionally NOT accepted: TASK item 36 requires the label to match one of
    the three strings exactly.  Legacy values ``численный факт`` and
    ``факт/закон`` are not canonical and normalize to ``None``.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace("ё", "е")
    cleaned = _WS_RE.sub(" ", cleaned)
    cleaned = cleaned.strip(" .,:;!?\"'«»")
    return cleaned if cleaned in LABEL_SET else None


def normalize_for_compare(text: str) -> str:
    """Normalize text for duplicate detection and grounding checks."""
    if not text:
        return ""
    cleaned = text.casefold().replace("ё", "е")
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def dedup_key(summary: str, text: str) -> str:
    """Stable key for TASK items 41-42 (same summary AND same text)."""
    payload = normalize_for_compare(summary) + "\x1f" + normalize_for_compare(text)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Position:
    """Where a block lives in the original extracted textbook text."""

    doc: str
    heading_path: tuple[str, ...] = ()
    char_start: int = 0
    char_end: int = 0
    line_start: int = 1
    line_end: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc,
            "heading_path": list(self.heading_path),
            "char_start": self.char_start,
            "char_end": self.char_end,
            "line_start": self.line_start,
            "line_end": self.line_end,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Position":
        return cls(
            doc=str(data.get("doc", "")),
            heading_path=tuple(str(item) for item in (data.get("heading_path") or ())),
            char_start=int(data.get("char_start", 0)),
            char_end=int(data.get("char_end", 0)),
            line_start=int(data.get("line_start", 1)),
            line_end=int(data.get("line_end", 1)),
        )


@dataclass
class Block:
    """A contiguous slice of one source document."""

    id: str
    order: int
    doc: str
    heading_path: tuple[str, ...]
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    tokens_est: int
    text: str

    def position(self) -> Position:
        return Position(
            doc=self.doc,
            heading_path=self.heading_path,
            char_start=self.char_start,
            char_end=self.char_end,
            line_start=self.line_start,
            line_end=self.line_end,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "order": self.order,
            "doc": self.doc,
            "heading_path": list(self.heading_path),
            "char_start": self.char_start,
            "char_end": self.char_end,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "tokens_est": self.tokens_est,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Block":
        return cls(
            id=str(data["id"]),
            order=int(data["order"]),
            doc=str(data["doc"]),
            heading_path=tuple(str(item) for item in (data.get("heading_path") or ())),
            char_start=int(data["char_start"]),
            char_end=int(data["char_end"]),
            line_start=int(data.get("line_start", 1)),
            line_end=int(data.get("line_end", 1)),
            tokens_est=int(data.get("tokens_est", 0)),
            text=str(data["text"]),
        )


@dataclass(frozen=True)
class ModelRecord:
    """A record exactly as the model returned it (before validation)."""

    label: str
    summary: str
    text: str
    block_id: str

    def as_dict(self) -> dict[str, str]:
        return {
            "label": self.label,
            "summary": self.summary,
            "text": self.text,
            "block_id": self.block_id,
        }


@dataclass
class Record:
    """A validated journal entry (TASK items 7, 33, 55)."""

    id: str
    label: str
    summary: str
    text: str
    block_id: str
    position: Position
    run_id: str = ""
    prompt_version: str = ""
    created_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "summary": self.summary,
            "text": self.text,
            "block_id": self.block_id,
            "position": self.position.as_dict(),
            "run_id": self.run_id,
            "prompt_version": self.prompt_version,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Record":
        return cls(
            id=str(data["id"]),
            label=str(data["label"]),
            summary=str(data["summary"]),
            text=str(data["text"]),
            block_id=str(data["block_id"]),
            position=Position.from_dict(data.get("position") or {}),
            run_id=str(data.get("run_id", "")),
            prompt_version=str(data.get("prompt_version", "")),
            created_at=str(data.get("created_at", "")),
        )


@dataclass
class BlockOptions:
    """Sizing options used by the splitter."""

    target_tokens: int = 1000
    min_tokens: int = 600
    max_tokens: int = 1400
    chars_per_token: float = 3.3

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_tokens": self.target_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
            "chars_per_token": self.chars_per_token,
        }


@dataclass
class SourceDocument:
    """One extracted document loaded from disk."""

    path: str
    name: str
    text: str
    file_sha256: str = ""