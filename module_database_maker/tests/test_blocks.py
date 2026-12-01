"""Tests for document loading, block splitting and ``blocks.json`` (CONTRACT 5.1/6.3)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import datetime
from pathlib import Path

import pytest

from source.blocks import (
    _parse_units,
    build_blocks,
    discover_documents,
    estimate_tokens,
    load_blocks,
    load_documents,
    save_blocks,
    split_documents,
    window_for,
)
from source.schema import BlockOptions, SourceDocument

#: Small blocks so a short document yields several of them.
OPTIONS = BlockOptions(target_tokens=100, min_tokens=50, max_tokens=120, chars_per_token=1.0)
#: Large blocks: headings plus one sentence fit together.
HEADING_OPTIONS = BlockOptions(target_tokens=150, min_tokens=50, max_tokens=220, chars_per_token=1.0)
#: Table / fence / formula units are far below ``max_tokens``.
ATOMIC_OPTIONS = BlockOptions(target_tokens=400, min_tokens=100, max_tokens=500, chars_per_token=1.0)
#: Used to force sentence and hard splits.
SPLIT_OPTIONS = BlockOptions(target_tokens=300, min_tokens=100, max_tokens=300, chars_per_token=1.0)


def _sentence(tag: str) -> str:
    return (
        f"Предложение {tag} содержит достаточно слов, чтобы текст абзаца "
        f"проверялся на нарезку без потери символов."
    )


def _paragraph(tag: str, count: int = 2) -> str:
    return " ".join(_sentence(f"{tag}-{index}") for index in range(1, count + 1))


def _write(path: Path, text: str) -> Path:
    # newline="\n" keeps the bytes identical to ``text`` on Windows as well.
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _line_of(text: str, offset: int) -> int:
    """Reference implementation of the 1-based line number of ``offset``."""
    return text.count("\n", 0, offset) + 1


def _by_name(documents: list[SourceDocument]) -> dict[str, SourceDocument]:
    return {document.name: document for document in documents}


def _block_with(blocks, needle: str):
    matches = [block for block in blocks if needle in block.text]
    assert len(matches) == 1, f"{needle!r} belongs to {len(matches)} blocks"
    return matches[0]


def _heading_only(block_text: str) -> bool:
    """True when a block has nothing but markdown headings / blank lines."""
    for line in block_text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return False
    return True


# --------------------------------------------------------------------------- #
# estimate_tokens / discovery / loading
# --------------------------------------------------------------------------- #


def test_estimate_tokens_is_ceil_with_floor_of_one():
    assert estimate_tokens("", 3.3) == 1
    assert estimate_tokens("a", 3.3) == 1
    assert estimate_tokens("abc", 3.3) == 1
    assert estimate_tokens("abcd", 3.3) == math.ceil(4 / 3.3) == 2
    assert estimate_tokens("x" * 100, 3.3) == math.ceil(100 / 3.3)
    assert estimate_tokens("x" * 100, 1.0) == 100
    assert estimate_tokens("x" * 3, 0.5) == 6


@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_estimate_tokens_rejects_non_positive_chars_per_token(bad):
    with pytest.raises(ValueError):
        estimate_tokens("text", bad)


def test_discover_documents_sorts_filters_and_deduplicates(tmp_path: Path):
    _write(tmp_path / "b.md", "b")
    _write(tmp_path / "A.md", "a")
    _write(tmp_path / "c.txt", "c")
    _write(tmp_path / "ignored.pdf", "pdf")
    nested = tmp_path / "nested"
    nested.mkdir()
    _write(nested / "z.md", "z")

    found = discover_documents([tmp_path])
    assert [path.name for path in found] == ["A.md", "b.md", "c.txt"]

    recursive = discover_documents([tmp_path], recursive=True)
    assert [path.name for path in recursive] == ["A.md", "b.md", "c.txt", "z.md"]

    # An explicit file is accepted and the same path twice is de-duplicated.
    direct = discover_documents([tmp_path / "A.md", tmp_path / "A.md", tmp_path])
    assert [path.name for path in direct] == ["A.md", "b.md", "c.txt"]


def test_discover_documents_empty_folder_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError) as error:
        discover_documents([tmp_path])
    assert ".md" in str(error.value)
    assert ".txt" in str(error.value)


def test_discover_documents_filters_unsupported_explicit_file(tmp_path: Path):
    _write(tmp_path / "book.pdf", "pdf")
    with pytest.raises(FileNotFoundError):
        discover_documents([tmp_path / "book.pdf"])


def test_discover_documents_missing_path_raises(tmp_path: Path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError) as error:
        discover_documents([missing])
    assert str(missing) in str(error.value)


def test_load_documents_strips_bom_and_normalizes_newlines(tmp_path: Path):
    raw = b"\xef\xbb\xbf# \xd0\x97\xd0\xb0\xd0\xb3\xd0\xbe\xd0\xbb\xd0\xbe\xd0\xb2\xd0\xbe\xd0\xba\r\n\r\n\xd0\x90\xd0\xb1\xd0\xb7\xd0\xb0\xd1\x86.\r\n"
    path = tmp_path / "book.md"
    path.write_bytes(raw)

    documents = load_documents([path])

    assert len(documents) == 1
    document = documents[0]
    assert document.name == "book.md"
    assert document.path == str(path)
    assert "\r" not in document.text
    assert document.text.startswith("# Заголовок")
    assert document.text == "# Заголовок\n\nАбзац.\n"
    assert document.file_sha256 == hashlib.sha256(raw).hexdigest()


def test_load_documents_without_source_markers_is_one_document(tmp_path: Path):
    path = _write(
        tmp_path / "plain.md",
        "# Книга\n\n<!-- обычный комментарий -->\n\nАбзац текста учебника.\n",
    )
    documents = load_documents([path])
    assert [document.name for document in documents] == ["plain.md"]
    assert documents[0].text.startswith("# Книга")


# --------------------------------------------------------------------------- #
# split_documents invariants (CONTRACT 5.1 items 1-7)
# --------------------------------------------------------------------------- #


def _two_document_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "input"
    folder.mkdir()
    _write(
        folder / "b_doc.md",
        "# Вторая книга\n\n" + _paragraph("бета") + "\n\n## Раздел\n\n" + _paragraph("гамма") + "\n",
    )
    _write(
        folder / "a_doc.md",
        "# Первая книга\n\n" + _paragraph("альфа") + "\n\n## Глава два\n\n" + _paragraph("дельта") + "\n",
    )
    return folder


def test_blocks_invariants_every_document(tmp_path: Path):
    folder = _two_document_folder(tmp_path)
    documents = load_documents([folder])
    assert [document.name for document in documents] == ["a_doc.md", "b_doc.md"]

    blocks = split_documents(documents, OPTIONS)
    assert len(blocks) >= 6

    # 1. Continuous B%06d ids / orders with no gaps.
    assert [block.order for block in blocks] == list(range(1, len(blocks) + 1))
    assert [block.id for block in blocks] == [f"B{order:06d}" for order in range(1, len(blocks) + 1)]

    # 7. Documents are grouped and follow the sorted document order.
    doc_order: list[str] = []
    for block in blocks:
        if not doc_order or doc_order[-1] != block.doc:
            doc_order.append(block.doc)
    assert doc_order == ["a_doc.md", "b_doc.md"]

    texts = _by_name(documents)
    for name, document in texts.items():
        own = [block for block in blocks if block.doc == name]
        assert own, f"{name} produced no blocks"
        text = document.text

        # 2. text is the exact slice of the source text.
        for block in own:
            assert text[block.char_start:block.char_end] == block.text

        # 3. Ordered, non-overlapping, full coverage.
        assert own[0].char_start == 0
        for previous, following in zip(own, own[1:]):
            assert previous.char_end == following.char_start
            assert previous.char_start < previous.char_end
        assert own[-1].char_end == len(text)

        # Blocks join back into the original document byte for byte.
        assert "".join(block.text for block in own) == text

        # 5. 1-based line numbers point at the original lines.
        for block in own:
            assert block.line_start == _line_of(text, block.char_start)
            assert block.line_end == _line_of(text, max(block.char_start, block.char_end - 1))
            assert block.line_start <= block.line_end

        # 6. tokens_est == ceil(len(text) / chars_per_token), minimum 1.
        for block in own:
            expected = max(1, math.ceil(len(block.text) / OPTIONS.chars_per_token))
            assert block.tokens_est == expected

        # A block is never only headings / whitespace.
        for block in own:
            assert block.text.strip()
            assert not _heading_only(block.text)


def test_blocks_never_cross_document_boundaries(tmp_path: Path):
    folder = _two_document_folder(tmp_path)
    blocks = split_documents(load_documents([folder]), OPTIONS)

    per_doc: dict[str, list[str]] = {}
    for block in blocks:
        per_doc.setdefault(block.doc, []).append(block.id)

    for index, block in enumerate(blocks):
        window = window_for(blocks, index, 2)
        assert window
        assert all(item.doc == block.doc for item in window)
        assert all(item.id in per_doc[block.doc] for item in window)

        first_of_document = index == 0 or blocks[index - 1].doc != block.doc
        last_of_document = index == len(blocks) - 1 or blocks[index + 1].doc != block.doc
        if first_of_document:
            assert window[0].id == per_doc[block.doc][0]
        if last_of_document:
            assert window[-1].id == per_doc[block.doc][-1]


def test_window_for_stays_inside_document_and_clips_edges(make_block):
    blocks = [
        make_block("B000001", "a1", doc="a.md"),
        make_block("B000002", "a2", doc="a.md"),
        make_block("B000003", "a3", doc="a.md"),
        make_block("B000004", "b1", doc="b.md"),
        make_block("B000005", "b2", doc="b.md"),
    ]

    assert [block.id for block in window_for(blocks, 0, 2)] == ["B000001", "B000002", "B000003"]
    assert [block.id for block in window_for(blocks, 2, 2)] == ["B000001", "B000002", "B000003"]
    assert [block.id for block in window_for(blocks, 3, 2)] == ["B000004", "B000005"]
    assert [block.id for block in window_for(blocks, 4, 2)] == ["B000004", "B000005"]
    assert [block.id for block in window_for(blocks, 2, 0)] == ["B000003"]
    assert [block.id for block in window_for(blocks, 1, 1)] == ["B000001", "B000002", "B000003"]


@pytest.mark.parametrize("bad_index", [-1, 5, 10])
def test_window_for_rejects_out_of_range_index(make_block, bad_index):
    blocks = [make_block("B000001", "a1"), make_block("B000002", "a2")]
    with pytest.raises(IndexError):
        window_for(blocks, bad_index, 2)


def test_window_for_rejects_non_integer_index(make_block):
    blocks = [make_block("B000001", "a1")]
    with pytest.raises(IndexError):
        window_for(blocks, "0", 2)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Atomic units: headings, tables, fences, display math, long paragraphs
# --------------------------------------------------------------------------- #


def test_heading_path_and_glued_headings():
    text = (
        "# Глава 1\n\n"
        + _sentence("Альфа")
        + "\n\n## § 2\n\n"
        + _sentence("Бета")
        + "\n\n# Глава 2\n\n"
        + _sentence("Гамма")
        + "\n"
    )
    document = SourceDocument(path="x.md", name="algebra_7.md", text=text)
    blocks = split_documents([document], HEADING_OPTIONS)

    alpha = _block_with(blocks, "Альфа")
    beta = _block_with(blocks, "Бета")
    gamma = _block_with(blocks, "Гамма")

    # heading_path is the stack of headings active where the block starts.
    assert alpha.heading_path == ("Глава 1",)
    assert beta.heading_path == ("Глава 1", "§ 2")
    assert gamma.heading_path == ("Глава 2",)

    # Heading-only runs are glued to the paragraph that follows them.
    assert alpha.text.startswith("# Глава 1")
    assert beta.text.startswith("## § 2")
    assert gamma.text.startswith("# Глава 2")
    for block in blocks:
        assert not _heading_only(block.text)


def test_consecutive_headings_are_glued_to_the_next_paragraph():
    text = "# Часть\n\n## Подчасть\n\n" + _sentence("Итог") + "\n"
    document = SourceDocument(path="x.md", name="book.md", text=text)
    blocks = split_documents([document], HEADING_OPTIONS)

    assert len(blocks) == 1
    block = blocks[0]
    assert block.text.startswith("# Часть\n\n## Подчасть")
    assert _sentence("Итог") in block.text
    assert block.heading_path == ("Часть", "Подчасть")


def test_table_fence_and_display_math_are_not_split():
    table = (
        "| Величина | Значение |\n"
        "| --- | --- |\n"
        "| Масса | 5 кг |\n"
        "| Сила | 10 Н |"
    )
    fence = "```python\ndef площадь(a, b):\n    return a * b\n```"
    formula = "$$E = mc^2$$"
    text = (
        "# Таблицы и формулы\n\n"
        f"{table}\n\n"
        f"{_paragraph('до таблицы')}\n\n"
        f"{fence}\n\n"
        f"{formula}\n\n"
        f"{_paragraph('после формулы')}\n"
    )

    document = SourceDocument(path="x.md", name="book.md", text=text)
    blocks = split_documents([document], ATOMIC_OPTIONS)

    assert len(blocks) >= 2
    assert any(table in block.text for block in blocks)
    assert any(fence in block.text for block in blocks)
    assert any(formula in block.text for block in blocks)
    # No fragment of an atomic unit leaks into a neighbouring block.
    starts = [block.char_start for block in blocks]
    for sentinel in (table, fence, formula):
        offset = text.index(sentinel)
        containing = [block for block in blocks if block.char_start <= offset < block.char_end]
        assert len(containing) == 1
        block = containing[0]
        assert block.text[offset - block.char_start:offset - block.char_start + len(sentinel)] == sentinel
    assert starts == sorted(starts)


def test_oversized_paragraph_is_split_by_sentences_within_max():
    paragraph = " ".join(_sentence(f"фраза-{index}") for index in range(1, 21))
    text = "# Длинный текст\n\n" + paragraph + "\n"
    document = SourceDocument(path="x.md", name="book.md", text=text)
    blocks = split_documents([document], SPLIT_OPTIONS)

    assert len(blocks) >= 5
    for block in blocks:
        assert len(block.text) <= SPLIT_OPTIONS.max_tokens
        assert block.tokens_est <= SPLIT_OPTIONS.max_tokens
    for block in blocks[:-1]:
        assert block.text.rstrip().endswith(".")
    assert "".join(block.text for block in blocks) == text


def test_hard_split_cuts_at_whitespace_within_max():
    text = " ".join(["слово"] * 300)
    document = SourceDocument(path="x.md", name="book.md", text=text)
    blocks = split_documents([document], SPLIT_OPTIONS)

    assert len(blocks) == 6
    for block in blocks:
        assert len(block.text) <= SPLIT_OPTIONS.max_tokens
        assert block.tokens_est <= SPLIT_OPTIONS.max_tokens
        assert block.text.strip()
    assert "".join(block.text for block in blocks) == text


def test_empty_and_whitespace_only_documents_produce_no_blocks():
    documents = [
        SourceDocument(path="a.md", name="a.md", text=""),
        SourceDocument(path="b.md", name="b.md", text="\n\n   \n\t\n"),
    ]
    assert split_documents(documents, OPTIONS) == []


# --------------------------------------------------------------------------- #
# Combined converted.md produced by module_pdf2md
# --------------------------------------------------------------------------- #


def _combined_converted_text() -> str:
    section_one = f"# algebra_7\n\n<!-- source: algebra_7.md -->\n\n{_paragraph('алгебра')}\n"
    section_two = f"# geometry_8\n\n<!-- source: geometry_8.md -->\n\n{_paragraph('геометрия')}\n"
    return section_one + "\n\n---\n\n" + section_two


def test_combined_converted_md_sections_use_absolute_offsets(tmp_path: Path):
    combined_text = _combined_converted_text()
    path = _write(tmp_path / "converted.md", combined_text)

    documents = load_documents([path])
    assert [document.name for document in documents] == ["algebra_7.md", "geometry_8.md"]
    assert all(document.path == str(path) for document in documents)
    expected_sha = hashlib.sha256(combined_text.encode("utf-8")).hexdigest()
    assert all(document.file_sha256 == expected_sha for document in documents)

    blocks = split_documents(documents, OPTIONS)
    geometry_start = combined_text.index("# geometry_8")

    assert blocks[0].doc == "algebra_7.md"
    assert blocks[0].char_start == 0
    algebra_blocks = [block for block in blocks if block.doc == "algebra_7.md"]
    geometry_blocks = [block for block in blocks if block.doc == "geometry_8.md"]
    assert algebra_blocks and geometry_blocks
    assert algebra_blocks[-1].char_end == geometry_start
    assert geometry_blocks[0].char_start == geometry_start
    assert geometry_blocks[-1].char_end == len(combined_text)

    # INVARIANT 5.1.2: offsets are absolute offsets in the original file.
    for block in blocks:
        assert combined_text[block.char_start:block.char_end] == block.text
        assert block.line_start == _line_of(combined_text, block.char_start)
        assert block.line_end == _line_of(combined_text, max(block.char_start, block.char_end - 1))

    # Windows stay inside their own section even in a combined file.
    for index, block in enumerate(blocks):
        window = window_for(blocks, index, 2)
        assert {item.doc for item in window} == {block.doc}


def test_combined_converted_md_is_read_from_disk_not_mutated(tmp_path: Path):
    combined_text = _combined_converted_text()
    path = _write(tmp_path / "converted.md", combined_text)
    load_documents([path])
    assert path.read_text(encoding="utf-8") == combined_text


# --------------------------------------------------------------------------- #
# build_blocks / blocks.json
# --------------------------------------------------------------------------- #


def test_build_blocks_meta_follows_contract(tmp_path: Path, config_factory):
    folder = _two_document_folder(tmp_path)
    cfg = config_factory(
        target_tokens=100,
        min_block_tokens=50,
        max_block_tokens=120,
        chars_per_token=1.0,
    )

    blocks, meta = build_blocks([folder], cfg)
    documents = load_documents([folder])

    assert meta["version"] == 1
    datetime.fromisoformat(meta["created_at"])
    assert meta["options"] == cfg.block_options().as_dict()
    # The requested inputs are stored (absolute) so a later run can tell
    # whether blocks.json was built from the same --input paths.
    assert meta["input_paths"] == [str(Path(folder).absolute())]
    assert [entry["name"] for entry in meta["documents"]] == ["a_doc.md", "b_doc.md"]
    assert meta["documents"][0]["blocks"] == len([block for block in blocks if block.doc == "a_doc.md"])
    assert meta["documents"][1]["blocks"] == len([block for block in blocks if block.doc == "b_doc.md"])
    assert meta["documents"][0]["chars"] == len(documents[0].text)

    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.name.encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(document.file_sha256.encode("utf-8"))
    assert meta["input_sha256"] == digest.hexdigest()

    second_blocks, second_meta = build_blocks([folder], cfg)
    assert [block.as_dict() for block in second_blocks] == [block.as_dict() for block in blocks]
    assert second_meta["input_sha256"] == meta["input_sha256"]


def test_build_blocks_records_empty_documents_without_blocks(tmp_path: Path, config_factory):
    folder = tmp_path / "input"
    folder.mkdir()
    _write(folder / "blank.md", "\n\n   \n")
    _write(folder / "real.md", "# Книга\n\n" + _sentence("реальная") + "\n")
    cfg = config_factory(target_tokens=100, min_block_tokens=50, max_block_tokens=120, chars_per_token=1.0)

    blocks, meta = build_blocks([folder], cfg)

    assert [entry["name"] for entry in meta["documents"]] == ["blank.md", "real.md"]
    assert meta["documents"][0]["blocks"] == 0
    assert meta["documents"][0]["chars"] == len("\n\n   \n")
    assert meta["documents"][1]["blocks"] == len(blocks)
    assert blocks and all(block.doc == "real.md" for block in blocks)


def test_save_load_blocks_round_trip(tmp_path: Path, config_factory):
    folder = _two_document_folder(tmp_path)
    cfg = config_factory(target_tokens=100, min_block_tokens=50, max_block_tokens=120, chars_per_token=1.0)
    blocks, meta = build_blocks([folder], cfg)
    target = tmp_path / "store" / "blocks.json"

    save_blocks(target, blocks, meta)
    loaded_blocks, loaded_meta = load_blocks(target)

    assert loaded_blocks == list(blocks)
    assert loaded_meta["version"] == 1
    assert loaded_meta["created_at"] == meta["created_at"]
    assert loaded_meta["input_sha256"] == meta["input_sha256"]
    assert loaded_meta["options"] == meta["options"]
    assert loaded_meta["documents"] == meta["documents"]
    assert "blocks" not in loaded_meta

    # Atomic write: no temporary files are left behind.
    assert [path.name for path in target.parent.iterdir()] == ["blocks.json"]


def test_save_blocks_rejects_unknown_meta_version(tmp_path: Path):
    target = tmp_path / "blocks.json"
    with pytest.raises(ValueError):
        save_blocks(target, [], {"version": 2})
    assert not target.exists()


def test_load_blocks_rejects_missing_file(tmp_path: Path):
    with pytest.raises(ValueError):
        load_blocks(tmp_path / "nope.json")


def _block_dict(**overrides: object) -> dict:
    payload = {
        "id": "B000001",
        "order": 1,
        "doc": "a.md",
        "heading_path": ["Глава 1"],
        "char_start": 0,
        "char_end": 5,
        "line_start": 1,
        "line_end": 1,
        "tokens_est": 2,
        "text": "Текст",
    }
    payload.update(overrides)
    return payload


def _missing_text_block() -> dict:
    payload = _block_dict()
    payload.pop("text")
    return payload


_BROKEN_BLOCKS_FILES = [
    ("not json", "not json"),
    ("top level list", "[]"),
    ("version two", json.dumps({"version": 2, "blocks": []})),
    ("missing blocks", json.dumps({"version": 1})),
    ("blocks not list", json.dumps({"version": 1, "blocks": "nope"})),
    ("block not object", json.dumps({"version": 1, "blocks": [1]})),
    ("order gap", json.dumps({"version": 1, "blocks": [_block_dict(order=2)]})),
    ("id mismatch", json.dumps({"version": 1, "blocks": [_block_dict(id="B000009")]})),
    ("reversed span", json.dumps({"version": 1, "blocks": [_block_dict(char_start=10, char_end=2)]})),
    ("missing field", json.dumps({"version": 1, "blocks": [_missing_text_block()]})),
]


@pytest.mark.parametrize("payload", [payload for _, payload in _BROKEN_BLOCKS_FILES],
                         ids=[case for case, _ in _BROKEN_BLOCKS_FILES])
def test_load_blocks_rejects_broken_files(tmp_path: Path, payload: str):
    target = _write(tmp_path / "blocks.json", payload)
    with pytest.raises(ValueError):
        load_blocks(target)


# --------------------------------------------------------------------------- #
# Unique document names and content-less documents
# --------------------------------------------------------------------------- #


def test_duplicate_file_names_are_made_unique(tmp_path: Path, config_factory):
    folder = tmp_path / "input"
    (folder / "a").mkdir(parents=True)
    (folder / "b").mkdir()
    _write(folder / "a" / "x.md", "# Книга А\n\n" + _paragraph("альфа") + "\n")
    _write(folder / "b" / "x.md", "# Книга Б\n\n" + _paragraph("бета") + "\n")

    cfg = config_factory(
        recursive=True,
        target_tokens=100,
        min_block_tokens=50,
        max_block_tokens=120,
        chars_per_token=1.0,
    )
    blocks, meta = build_blocks([folder], cfg)

    names = [entry["name"] for entry in meta["documents"]]
    assert len(names) == 2
    assert len(set(names)) == 2, f"document names must be unique: {names}"
    # The first file keeps its name, the later one gets its parent folder.
    assert "x.md" in names
    assert "b/x.md" in names
    assert {block.doc for block in blocks} == set(names)

    for name in names:
        assert any(block.doc == name for block in blocks), f"{name} produced no blocks"

    # No context window may straddle the two documents.
    for index in range(len(blocks)):
        window = window_for(blocks, index, 2)
        assert len({block.doc for block in window}) == 1, f"window at {index} mixes documents"

    # "альфа" and "бета" live in different documents and different windows.
    alpha = _block_with(blocks, "альфа-1")
    beta = _block_with(blocks, "бета-1")
    assert alpha.doc != beta.doc


def test_heading_only_document_produces_no_blocks(tmp_path: Path, config_factory, caplog):
    folder = tmp_path / "input"
    folder.mkdir()
    _write(folder / "headings.md", "# A\n\n## B\n")
    _write(folder / "real.md", "# Книга\n\n" + _sentence("реальная") + "\n")
    cfg = config_factory(
        target_tokens=100, min_block_tokens=50, max_block_tokens=120, chars_per_token=1.0
    )

    with caplog.at_level(logging.WARNING, logger="dbmaker"):
        blocks, meta = build_blocks([folder], cfg)

    by_name = {entry["name"]: entry for entry in meta["documents"]}
    assert list(by_name) == ["headings.md", "real.md"]
    assert by_name["headings.md"]["blocks"] == 0
    assert by_name["headings.md"]["chars"] == len("# A\n\n## B\n")
    assert by_name["real.md"]["blocks"] == 1

    # Blocks are numbered without a gap even though the first document is empty.
    assert [block.id for block in blocks] == ["B000001"]
    assert [block.order for block in blocks] == [1]
    assert blocks[0].doc == "real.md"
    assert blocks[0].text.strip()

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "headings.md" in messages
    assert "no content" in messages


def test_only_content_less_documents_build_an_empty_block_list(tmp_path: Path, config_factory):
    folder = tmp_path / "input"
    folder.mkdir()
    _write(folder / "headings.md", "# A\n\n## B\n")
    _write(folder / "rules.md", "---\n\n***\n")
    cfg = config_factory(
        target_tokens=100, min_block_tokens=50, max_block_tokens=120, chars_per_token=1.0
    )

    blocks, meta = build_blocks([folder], cfg)

    assert blocks == []
    assert [entry["name"] for entry in meta["documents"]] == ["headings.md", "rules.md"]
    assert [entry["blocks"] for entry in meta["documents"]] == [0, 0]


@pytest.mark.parametrize("char", ["`", "~"])
def test_four_char_fence_keeps_three_char_line_inside(char: str):
    opener = char * 4
    inner = char * 3
    fence = f"{opener}markdown\n{inner}python\nprint('ok')\n{inner}\n{opener}"
    text = "# Код\n\n" + fence + "\n\n" + _paragraph("после кода") + "\n"

    units = _parse_units(text)
    fences = [unit for unit in units if unit.kind == "fence"]

    assert len(fences) == 1, "a 3-character line must not close a 4-character fence"
    unit = fences[0]
    # The unit starts at the glued heading and covers the whole fence, closer included.
    assert text[unit.start:unit.end] == "# Код\n\n" + fence + "\n"

    blocks = split_documents(
        [SourceDocument(path="x.md", name="book.md", text=text)], OPTIONS
    )
    offset = text.index(fence)
    containing = [block for block in blocks if block.char_start <= offset < block.char_end]
    assert len(containing) == 1