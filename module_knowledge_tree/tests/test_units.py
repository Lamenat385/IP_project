from __future__ import annotations

import pytest

from source.kb.schema import Unit
from source.kb.units import make_units


def rec(
    uid: str,
    *,
    summary: str = "",
    doc: str = "d.pdf",
    journal_id: int = 1,
    heading_path=(),
    label: str = "факт",
) -> dict:
    return {
        "uid": uid,
        "label": label,
        "summary": summary,
        "text": f"text {uid}",
        "doc": doc,
        "heading_path": list(heading_path),
        "journal_id": journal_id,
        "source_id": uid,
        "block_id": "",
    }


def test_make_units_empty():
    assert make_units([]) == []
    assert make_units((), chunk_size=1) == []


def test_make_units_windows_and_ids():
    records = [rec(f"u{i}", heading_path=["Глава"], doc="book.pdf") for i in range(1, 6)]
    units = make_units(records, chunk_size=2)
    assert [u.unit_id for u in units] == ["U000001", "U000002", "U000003"]
    assert [u.record_uids for u in units] == [
        ("u1", "u2"),
        ("u3", "u4"),
        ("u5",),
    ]
    assert all(isinstance(u, Unit) for u in units)
    assert all(u.doc == "book.pdf" and u.heading == "Глава" for u in units)


def test_make_units_heading_boundaries():
    records = [
        rec("a1", heading_path=["Глава 1"]),
        rec("a2", heading_path=["Глава 1"]),
        rec("b1", heading_path=["Глава 2"]),
        rec("c1", heading_path=["Часть", "Глава 3", ""]),
        rec("c2", heading_path=["Часть", "Глава 3", "  "]),
    ]
    units = make_units(records, chunk_size=10)
    assert [u.record_uids for u in units] == [
        ("a1", "a2"),
        ("b1",),
        ("c1", "c2"),
    ]
    assert [u.heading for u in units] == ["Глава 1", "Глава 2", "Глава 3"]
    assert [u.unit_id for u in units] == ["U000001", "U000002", "U000003"]


def test_make_units_consecutive_only_runs():
    records = [
        rec("h1a", heading_path=["H1"]),
        rec("h2", heading_path=["H2"]),
        rec("h1b", heading_path=["H1"]),
    ]
    units = make_units(records, chunk_size=10)
    assert [u.record_uids for u in units] == [("h1a",), ("h2",), ("h1b",)]
    assert [u.heading for u in units] == ["H1", "H2", "H1"]
    assert [u.unit_id for u in units] == ["U000001", "U000002", "U000003"]


def test_make_units_separates_by_doc_and_journal():
    records = [
        rec("a", doc="d1", heading_path=["H"]),
        rec("b", doc="d2", heading_path=["H"]),
        rec("c", doc="d2", journal_id=2, heading_path=["H"]),
        rec("d", doc="d2", journal_id=2, heading_path=["H"]),
    ]
    units = make_units(records, chunk_size=10)
    assert [u.record_uids for u in units] == [("a",), ("b",), ("c", "d")]
    assert [u.doc for u in units] == ["d1", "d2", "d2"]
    assert [u.heading for u in units] == ["H", "H", "H"]


def test_make_units_without_heading_grouped_by_doc():
    records = [
        rec("a1", heading_path=[]),
        rec("a2", heading_path=["", "   "]),
        rec("a3", heading_path=[]),
        rec("b1", doc="other.pdf", heading_path=[]),
        rec("c1", journal_id=2, heading_path=[]),
    ]
    units = make_units(records, chunk_size=2)
    assert [u.record_uids for u in units] == [
        ("a1", "a2"),
        ("a3",),
        ("b1",),
        ("c1",),
    ]
    assert all(u.heading == "" for u in units)
    assert [u.doc for u in units] == ["d.pdf", "d.pdf", "other.pdf", "d.pdf"]


def test_make_units_samples_first_middle_last():
    summaries = ["первая", "x", "средняя", "y", "последняя"]
    records = [
        rec(f"u{i}", summary=summaries[i], heading_path=["H"])
        for i in range(len(summaries))
    ]
    units = make_units(records, chunk_size=10)
    assert units[0].samples == ("первая", "средняя", "последняя")


def test_make_units_samples_skip_empty_and_duplicates():
    records = [
        rec("u1", summary="", heading_path=["H"]),
        rec("u2", summary="одна", heading_path=["H"]),
        rec("u3", summary="  ", heading_path=["H"]),
        rec("u4", summary="одна", heading_path=["H"]),
        rec("u5", summary="", heading_path=["H"]),
    ]
    units = make_units(records, chunk_size=10)
    assert units[0].samples == ("одна",)

    single = make_units([rec("s", summary="только", heading_path=["H"])])
    assert single[0].samples == ("только",)

    two = make_units(
        [
            rec("t1", summary="a", heading_path=["H"]),
            rec("t2", summary="b", heading_path=["H"]),
        ]
    )
    assert two[0].samples == ("a", "b")

    no_summaries = make_units(
        [rec("n1", summary="", heading_path=["H"])], chunk_size=10
    )
    assert no_summaries[0].samples == ()


def test_make_units_order_matches_input():
    records = [
        rec("x1", journal_id=2, doc="z.pdf", heading_path=["Z"]),
        rec("x2", journal_id=2, doc="z.pdf", heading_path=["Z"]),
        rec("x3", journal_id=1, doc="a.pdf", heading_path=["A"]),
        rec("x4", journal_id=1, doc="a.pdf", heading_path=[]),
    ]
    units = make_units(records, chunk_size=1)
    assert [u.unit_id for u in units] == [
        "U000001", "U000002", "U000003", "U000004",
    ]
    assert [u.record_uids for u in units] == [
        ("x1",), ("x2",), ("x3",), ("x4",),
    ]
    assert [u.doc for u in units] == ["z.pdf", "z.pdf", "a.pdf", "a.pdf"]


def test_make_units_heading_path_as_json_string_defensive():
    records = [rec("u1")]
    records[0]["heading_path"] = '["Часть", "Глава"]'
    units = make_units(records)
    assert units[0].heading == "Глава"


def test_make_units_rejects_bad_chunk_size():
    with pytest.raises(ValueError):
        make_units([rec("u1")], chunk_size=0)
    with pytest.raises(ValueError):
        make_units([rec("u1")], chunk_size=-3)
