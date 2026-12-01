"""Document loading, block splitting and ``blocks.json`` persistence.

Every document is processed on its own: block numbering is continuous across
the whole input folder but a block never spans two documents (CONTRACT 2, 5.1).
Block text is always an exact slice of the (newline-normalized) source text, so
``doc_text[block.char_start:block.char_end] == block.text`` holds for the
original file, including sections of a combined ``converted.md``.

Document names are made unique per build, because ``Block.doc`` is only a name
and :func:`window_for` groups blocks by it.  When two discovered files share a
file name (``a/x.md`` and ``b/x.md`` with ``--recursive``, or two sections of
one ``converted.md`` with the same ``<!-- source: ... -->`` marker), the first
document keeps its name and every later one is renamed deterministically by
prefixing its parent folder (``b/x.md``).  If that still collides, more parent
components are added (``parent/b/x.md``) and, as a last resort, a numeric
suffix (``x.md (2)``, ``x.md (3)``, ...).  The name is applied before splitting,
so ``Block.doc``, the ``documents`` meta and journal positions all agree.

A document whose text holds nothing but headings, rules and whitespace has no
content and therefore produces no blocks at all; it is still listed in the
``documents`` meta with ``"blocks": 0``.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from .config import Config
from .schema import Block, BlockOptions, SourceDocument

#: Extensions understood by :func:`discover_documents`.
DOCUMENT_SUFFIXES: tuple[str, ...] = (".md", ".txt")

#: Marker written by ``docconvert`` between documents of a combined file.
SOURCE_MARKER_RE = re.compile(r"<!--\s*source:\s*(?P<name>[^>]*?)\s*-->")

_HEADING_RE = re.compile(r"^[ \t]{0,3}(?P<hashes>#{1,6})[ \t]+(?P<title>.*?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_TABLE_RE = re.compile(r"^[ \t]{0,3}\|")
_RULE_RE = re.compile(r"^[ \t]{0,3}(?:-{3,}|\*{3,}|_{3,})[ \t]*$")
_SENTENCE_RE = re.compile(r"[.!?…]+[\"'»)\]]*[ \t]+")

_HARD_SPLIT_BACKOFF = 0.2

_ID_TEMPLATE = "B{order:06d}"

_LOGGER = logging.getLogger("dbmaker")


@dataclass
class _Line:
    """One physical line: 1-based number, offsets and raw content."""

    number: int
    start: int
    end: int  # offset of the line end (before "\n")
    raw: str


@dataclass
class _Unit:
    """An atomic piece of a document (paragraph, table, fence, math, ...)."""

    start: int
    end: int
    heading_path: tuple[str, ...]
    kind: str


@dataclass
class _Piece:
    """A unit or a fragment of an oversized unit that can enter a block."""

    start: int
    end: int
    heading_path: tuple[str, ...]


@dataclass
class _SectionDocument(SourceDocument):
    """A section of a combined file; offsets stay relative to the whole file."""

    base_offset: int = 0
    line_offset: int = 0


class _LineIndex:
    """Maps character offsets to 1-based line numbers."""

    def __init__(self, text: str) -> None:
        self._starts: list[int] = [0]
        for match in re.finditer("\n", text):
            self._starts.append(match.end())

    def line_of(self, offset: int) -> int:
        if offset < 0:
            offset = 0
        return bisect.bisect_right(self._starts, offset)


# --------------------------------------------------------------------------- #
# Discovery and loading
# --------------------------------------------------------------------------- #


def discover_documents(inputs: Sequence[Path], recursive: bool = False) -> list[Path]:
    """Return the ``*.md``/``*.txt`` files under ``inputs``, sorted by name.

    A document passed explicitly is accepted as-is; folders are scanned with or
    without recursion.  Missing paths or an empty result raise
    :class:`FileNotFoundError` naming every offending path.
    """
    found: list[Path] = []
    missing: list[Path] = []

    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            if path.suffix.lower() in DOCUMENT_SUFFIXES:
                found.append(path)
        elif path.is_dir():
            iterator: Iterable[Path] = path.rglob("*") if recursive else path.glob("*")
            for child in iterator:
                if child.is_file() and child.suffix.lower() in DOCUMENT_SUFFIXES:
                    found.append(child)
        else:
            missing.append(path)

    if missing:
        listing = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"input path(s) not found: {listing}")

    unique: dict[str, Path] = {}
    for path in found:
        try:
            key = os.path.normcase(str(path.resolve()))
        except OSError:
            key = os.path.normcase(str(path))
        unique.setdefault(key, path)

    documents = sorted(unique.values(), key=lambda path: (path.name.casefold(), path.name, str(path).casefold()))
    if not documents:
        listing = ", ".join(str(path) for path in inputs)
        raise FileNotFoundError(f"no {', '.join(DOCUMENT_SUFFIXES)} documents found in: {listing}")
    return documents


def _split_sections(text: str) -> list[tuple[str, int, int]] | None:
    """Split a combined ``converted.md`` into ``(name, start, end)`` ranges.

    ``start`` is the beginning of the section (the title heading right above
    the marker when there is one), ``end`` is the start of the next section.
    Returns ``None`` when the file has no ``<!-- source: ... -->`` markers.
    """
    markers = list(SOURCE_MARKER_RE.finditer(text))
    if not markers:
        return None

    section_starts: list[tuple[str, int]] = []
    for match in markers:
        name = match.group("name").strip().strip("\"'")
        if not name:
            name = f"section_{len(section_starts) + 1}"
        section_starts.append((name, _section_start(text, match.start())))

    sections: list[tuple[str, int, int]] = []
    for index, (name, start) in enumerate(section_starts):
        end = section_starts[index + 1][1] if index + 1 < len(section_starts) else len(text)
        if end < start:
            end = start
        sections.append((name, start, end))
    return sections


def _section_start(text: str, marker_start: int) -> int:
    """Walk back from a marker over blank lines / rules to its title heading."""
    line_start = text.rfind("\n", 0, marker_start) + 1
    position = line_start
    while position > 0:
        previous_start = text.rfind("\n", 0, position - 1) + 1
        if previous_start == position:
            break
        line = text[previous_start:position].strip()
        if _HEADING_RE.match(line):
            return previous_start
        if not line or _RULE_RE.match(line):
            position = previous_start
            continue
        break
    return line_start


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _parent_components(document: SourceDocument) -> list[str]:
    """Return the document's parent folder names, nearest first."""
    components: list[str] = []
    current = Path(document.path).parent
    while True:
        if current.name:
            components.append(current.name)
        parent = current.parent
        if parent == current:
            break
        current = parent
    return components


def _disambiguate_name(document: SourceDocument, taken: set[str]) -> str:
    """Return a unique name for a duplicate document (see the module docstring)."""
    name = document.name
    components = _parent_components(document)
    for depth in range(1, len(components) + 1):
        candidate = "/".join(components[:depth][::-1] + [name])
        if candidate not in taken:
            return candidate

    base = "/".join(components[::-1] + [name]) if components else name
    suffix = 2
    while f"{base} ({suffix})" in taken:
        suffix += 1
    return f"{base} ({suffix})"


def _unique_document_names(documents: Sequence[SourceDocument]) -> None:
    """Rename later duplicates so every ``doc`` name identifies one document.

    The first document with a given name keeps it; later ones get their parent
    folder(s) prefixed and, if that is still taken, a numeric suffix.  Original
    names always stay reserved, so a renamed document can never shadow the
    first document that legitimately keeps a name.
    """
    reserved = {document.name for document in documents}
    assigned: set[str] = set()
    seen: set[str] = set()
    for document in documents:
        if document.name not in seen:
            seen.add(document.name)
            assigned.add(document.name)
            continue
        document.name = _disambiguate_name(document, reserved | assigned)
        assigned.add(document.name)


def load_documents(inputs: Sequence[Path], recursive: bool = False) -> list[SourceDocument]:
    """Read every document as UTF-8 (BOM stripped, newlines normalized)."""
    documents: list[SourceDocument] = []

    for path in discover_documents(inputs, recursive):
        try:
            raw_bytes = path.read_bytes()
            text = _normalize_text(path.read_text(encoding="utf-8-sig"))
        except UnicodeDecodeError as exc:  # pragma: no cover - defensive
            raise ValueError(f"cannot decode {path} as UTF-8: {exc}") from exc

        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        sections = _split_sections(text)
        if sections is None:
            documents.append(
                SourceDocument(path=str(path), name=path.name, text=text, file_sha256=file_sha256)
            )
            continue

        file_lines = _LineIndex(text)
        for name, start, end in sections:
            documents.append(
                _SectionDocument(
                    path=str(path),
                    name=name,
                    text=text[start:end],
                    file_sha256=file_sha256,
                    base_offset=start,
                    line_offset=file_lines.line_of(start) - 1,
                )
            )

    _unique_document_names(documents)
    documents.sort(key=lambda doc: (doc.name.casefold(), doc.name))
    return documents


def _resolve_offsets(document: SourceDocument) -> tuple[int, int]:
    """Return ``(char offset, line offset)`` of this document inside its file.

    Sections of a combined ``converted.md`` carry the offsets of their slice, so
    block positions and line numbers refer to the original file (CONTRACT 6.3).
    Plain documents and hand-built ones start at zero.
    """
    base = int(getattr(document, "base_offset", 0) or 0)
    line_offset = int(getattr(document, "line_offset", 0) or 0)
    return base, line_offset


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #


def estimate_tokens(text: str, chars_per_token: float) -> int:
    """``ceil(len(text) / chars_per_token)`` with a floor of one token."""
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be > 0")
    return max(1, math.ceil(len(text) / chars_per_token))


def _iter_lines(text: str) -> list[_Line]:
    lines: list[_Line] = []
    position = 0
    number = 1
    length = len(text)
    while position < length:
        newline = text.find("\n", position)
        if newline < 0:
            lines.append(_Line(number=number, start=position, end=length, raw=text[position:]))
            break
        lines.append(_Line(number=number, start=position, end=newline, raw=text[position:newline]))
        position = newline + 1
        number += 1
    return lines


def _parse_units(text: str) -> list[_Unit]:
    """Split text into atomic units, gluing heading-only runs to the next unit."""
    lines = _iter_lines(text)
    total = len(lines)
    units: list[_Unit] = []
    stack: list[tuple[int, str]] = []
    pending_start: int | None = None
    index = 0

    def line_end(after: int) -> int:
        """Offset just past line ``after`` (including its newline)."""
        if after + 1 < total:
            return lines[after + 1].start
        return len(text)

    def emit(first: int, last: int, kind: str) -> None:
        nonlocal pending_start
        start = pending_start if pending_start is not None else lines[first].start
        pending_start = None
        units.append(
            _Unit(
                start=start,
                end=line_end(last),
                heading_path=tuple(title for _, title in stack),
                kind=kind,
            )
        )

    while index < total:
        line = lines[index]
        raw = line.raw
        stripped = raw.strip()

        if not stripped:
            index += 1
            continue

        fence = _FENCE_RE.match(raw)
        if fence:
            marker = fence.group("fence")
            char = marker[0]
            # Only a run of at least the opening length closes the fence, so a
            # 3-backtick line inside a 4-backtick fence stays inside it.
            closing_re = re.compile(rf"^[ \t]{{0,3}}{re.escape(char)}{{{len(marker)},}}")
            closing = index + 1
            while closing < total:
                if closing_re.match(lines[closing].raw):
                    closing += 1
                    break
                closing += 1
            emit(index, closing - 1, "fence")
            index = closing
            continue

        if stripped.startswith("$$"):
            if stripped.count("$$") >= 2:
                # Complete display formula on one line (possibly with trailing text).
                closing = index
            else:
                probe = index + 1
                while probe < total and "$$" not in lines[probe].raw:
                    probe += 1
                closing = probe if probe < total else total - 1
            emit(index, closing, "math")
            index = closing + 1
            continue

        if _TABLE_RE.match(raw):
            closing = index
            while closing + 1 < total and _TABLE_RE.match(lines[closing + 1].raw):
                closing += 1
            emit(index, closing, "table")
            index = closing + 1
            continue

        heading = _HEADING_RE.match(raw)
        if heading:
            level = len(heading.group("hashes"))
            title = heading.group("title").strip()
            stack = [entry for entry in stack if entry[0] < level]
            if title:
                stack.append((level, title))
            if pending_start is None:
                pending_start = line.start
            index += 1
            continue

        if _RULE_RE.match(raw):
            emit(index, index, "rule")
            index += 1
            continue

        closing = index
        while closing + 1 < total:
            candidate = lines[closing + 1].raw
            if not candidate.strip():
                break
            if (
                _FENCE_RE.match(candidate)
                or candidate.strip().startswith("$$")
                or _TABLE_RE.match(candidate)
                or _HEADING_RE.match(candidate)
                or _RULE_RE.match(candidate)
            ):
                break
            closing += 1
        emit(index, closing, "paragraph")
        index = closing + 1

    return units


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[_Piece]:
    """Cut an over-long fragment at ``max_chars``, preferring a whitespace break."""
    pieces: list[_Piece] = []
    cursor = start
    while end - cursor > max_chars:
        limit = cursor + max_chars
        floor = cursor + int(max_chars * (1.0 - _HARD_SPLIT_BACKOFF))
        cut = limit
        probe = limit
        while probe > floor:
            if text[probe - 1].isspace():
                cut = probe
                break
            probe -= 1
        if cut <= cursor:  # pragma: no cover - defensive
            cut = limit
        pieces.append(_Piece(start=cursor, end=cut, heading_path=()))
        cursor = cut
    if end > cursor:
        pieces.append(_Piece(start=cursor, end=end, heading_path=()))
    return pieces


def _expand_unit(text: str, unit: _Unit, max_chars: int) -> list[_Piece]:
    """Return block-sized pieces for one unit, splitting only when necessary."""
    if unit.end - unit.start <= max_chars:
        return [_Piece(start=unit.start, end=unit.end, heading_path=unit.heading_path)]

    sentences: list[tuple[int, int]] = []
    cursor = unit.start
    for match in _SENTENCE_RE.finditer(text, unit.start, unit.end):
        sentences.append((cursor, match.end()))
        cursor = match.end()
    sentences.append((cursor, unit.end))

    spans: list[tuple[int, int]] = []
    span_start, span_end = sentences[0]
    for sentence_start, sentence_end in sentences[1:]:
        if sentence_end - span_start > max_chars:
            spans.append((span_start, span_end))
            span_start, span_end = sentence_start, sentence_end
        else:
            span_end = sentence_end
    spans.append((span_start, span_end))

    pieces: list[_Piece] = []
    for span_start, span_end in spans:
        if span_end - span_start > max_chars:
            for piece in _hard_split(text, span_start, span_end, max_chars):
                pieces.append(_Piece(start=piece.start, end=piece.end, heading_path=unit.heading_path))
        else:
            pieces.append(_Piece(start=span_start, end=span_end, heading_path=unit.heading_path))
    return pieces


def _group_pieces(
    pieces: Sequence[_Piece], options: BlockOptions
) -> list[list[_Piece]]:
    """Greedily pack pieces into ~``target_tokens`` groups, never past the max."""
    if not pieces:
        return []

    max_chars = max(1, int(round(options.max_tokens * options.chars_per_token)))
    min_chars = max(1, int(round(options.min_tokens * options.chars_per_token)))
    target_chars = max(1, int(round(options.target_tokens * options.chars_per_token)))

    groups: list[list[_Piece]] = []
    current: list[_Piece] = [pieces[0]]
    for piece in pieces[1:]:
        current_length = current[-1].end - current[0].start
        growth = piece.end - current[-1].end
        if current_length + growth > max_chars or current_length >= target_chars:
            groups.append(current)
            current = [piece]
        else:
            current.append(piece)
    groups.append(current)

    if len(groups) > 1:
        last = groups[-1]
        previous = groups[-2]
        last_length = last[-1].end - last[0].start
        merged_length = previous[-1].end - previous[0].start + last_length
        if last_length < min_chars and merged_length <= max_chars:
            previous.extend(groups.pop())

    return groups


def _piece_has_content(text: str, start: int, end: int) -> bool:
    """True when the slice holds something besides headings, rules and blanks."""
    for line in text[start:end].splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _HEADING_RE.match(line) or _RULE_RE.match(line):
            continue
        return True
    return False


def _split_document(document: SourceDocument, first_order: int, options: BlockOptions) -> list[Block]:
    """Split one document into blocks numbered from ``first_order + 1``."""
    text = document.text
    if not text.strip():
        return []

    base, line_offset = _resolve_offsets(document)
    local_lines = _LineIndex(text)
    units = _parse_units(text)
    max_chars = max(1, int(round(options.max_tokens * options.chars_per_token)))

    pieces: list[_Piece] = []
    for unit in units:
        pieces.extend(_expand_unit(text, unit, max_chars))

    # Heading/rule-only slices carry no knowledge: never hand them to the model.
    pieces = [piece for piece in pieces if _piece_has_content(text, piece.start, piece.end)]
    if not pieces:
        # Document made only of headings / rules / whitespace: it has no
        # content, so it yields zero blocks instead of a heading-only block.
        _LOGGER.warning(
            "document %s has no content (only headings/rules/whitespace); producing no blocks",
            document.name,
        )
        return []

    groups = _group_pieces(pieces, options)

    blocks: list[Block] = []
    starts = [0] + [group[0].start for group in groups[1:]]
    for group_index, group in enumerate(groups):
        start = starts[group_index]
        end = starts[group_index + 1] if group_index + 1 < len(groups) else len(text)
        if end < start:
            end = start

        chunk = text[start:end]
        if not chunk.strip():
            continue

        order = first_order + len(blocks) + 1
        line_start = line_offset + local_lines.line_of(start)
        line_end = line_offset + local_lines.line_of(max(start, end - 1))
        blocks.append(
            Block(
                id=_ID_TEMPLATE.format(order=order),
                order=order,
                doc=document.name,
                heading_path=group[0].heading_path,
                char_start=base + start,
                char_end=base + end,
                line_start=line_start,
                line_end=line_end,
                tokens_est=estimate_tokens(chunk, options.chars_per_token),
                text=chunk,
            )
        )

    return blocks


def split_documents(documents: Sequence[SourceDocument], options: BlockOptions) -> list[Block]:
    """Split every document separately, numbering blocks continuously."""
    blocks: list[Block] = []
    for document in documents:
        blocks.extend(_split_document(document, len(blocks), options))
    return blocks


def window_for(blocks: Sequence[Block], index: int, radius: int) -> list[Block]:
    """Context window around ``index``, clipped to the same document."""
    if not isinstance(index, int) or index < 0 or index >= len(blocks):
        raise IndexError(f"block index out of range: {index!r}")

    doc = blocks[index].doc
    left = max(0, index - radius)
    while left < index and blocks[left].doc != doc:
        left += 1
    right = min(len(blocks) - 1, index + radius)
    while right > index and blocks[right].doc != doc:
        right -= 1
    return list(blocks[left : right + 1])


# --------------------------------------------------------------------------- #
# blocks.json
# --------------------------------------------------------------------------- #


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


def _input_sha256(documents: Sequence[SourceDocument]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.name.encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(document.file_sha256.encode("utf-8"))
    return digest.hexdigest()


def build_blocks(inputs: Sequence[Path], cfg: Config) -> tuple[list[Block], dict]:
    """Load documents, split them and return ``(blocks, meta)`` for 5.1."""
    documents = load_documents(inputs, cfg.recursive)
    options = cfg.block_options()

    blocks: list[Block] = []
    documents_meta: list[dict] = []
    for document in documents:
        document_blocks = _split_document(document, len(blocks), options)
        blocks.extend(document_blocks)
        documents_meta.append(
            {
                "name": document.name,
                "path": document.path,
                "sha256": document.file_sha256,
                "chars": len(document.text),
                "blocks": len(document_blocks),
            }
        )

    meta: dict = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_sha256": _input_sha256(documents),
        "input_paths": [os.path.abspath(str(item)) for item in inputs],
        "documents": documents_meta,
        "options": options.as_dict(),
    }
    return blocks, meta


def save_blocks(path: Path, blocks: Sequence[Block], meta: dict) -> None:
    """Atomically write ``blocks.json`` (CONTRACT 5.1)."""
    payload: dict = {
        "version": 1,
        "created_at": meta.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "input_sha256": meta.get("input_sha256", ""),
        "input_paths": meta.get("input_paths", []),
        "documents": meta.get("documents", []),
        "options": meta.get("options", {}),
        "blocks": [block.as_dict() for block in blocks],
    }
    version = meta.get("version", 1)
    if version != 1:
        raise ValueError(f"unsupported blocks meta version: {version!r}")
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def load_blocks(path: Path) -> tuple[list[Block], dict]:
    """Read ``blocks.json`` back into ``(blocks, meta)``; raise ``ValueError`` if broken."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read blocks file {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid blocks file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"invalid blocks file {path}: top-level value must be an object")
    version = data.get("version")
    if version != 1:
        raise ValueError(f"unsupported blocks version: {version!r}")

    raw_blocks = data.get("blocks")
    if not isinstance(raw_blocks, list):
        raise ValueError(f"invalid blocks file {path}: 'blocks' must be a list")

    blocks: list[Block] = []
    expected_order = 1
    for item in raw_blocks:
        if not isinstance(item, dict):
            raise ValueError(f"invalid blocks file {path}: block entries must be objects")
        try:
            block = Block.from_dict(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid block entry in {path}: {exc}") from exc
        if block.order != expected_order:
            raise ValueError(
                f"invalid blocks file {path}: expected order {expected_order}, got {block.order}"
            )
        if block.id != _ID_TEMPLATE.format(order=block.order):
            raise ValueError(f"invalid blocks file {path}: id {block.id!r} does not match order {block.order}")
        if block.char_end < block.char_start:
            raise ValueError(f"invalid blocks file {path}: block {block.id} has char_end < char_start")
        blocks.append(block)
        expected_order += 1

    meta = {key: value for key, value in data.items() if key != "blocks"}
    return blocks, meta