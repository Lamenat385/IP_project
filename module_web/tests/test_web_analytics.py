from __future__ import annotations

import sqlite3

import pytest

from source.web import analytics


@pytest.fixture
def sample_kb(make_kb):
    nodes = [
        {
            "node_id": 1,
            "parent_id": None,
            "title": "Корпус",
            "summary": "Корень дерева",
            "keywords": ["корпус"],
        },
        {
            "node_id": 2,
            "parent_id": 1,
            "title": "Матрицы",
            "summary": "Линейная алгебра: матрицы",
            "keywords": ["матрицы"],
        },
        {
            "node_id": 3,
            "parent_id": 2,
            "title": "Определения",
            "summary": "Определение матрицы",
            "keywords": ["матрица"],
        },
        {
            "node_id": 4,
            "parent_id": 2,
            "title": "Операции",
            "summary": "Умножение матриц",
            "keywords": ["умножение"],
        },
        {
            "node_id": 5,
            "parent_id": 1,
            "title": "Множества",
            "summary": "Теория множеств",
            "keywords": ["множества"],
        },
        {
            "node_id": 6,
            "parent_id": 5,
            "title": "Правила",
            "summary": "Правила де Моргана",
            "keywords": ["де Моргана"],
        },
        {
            "node_id": 7,
            "parent_id": 1,
            "title": "Пустая тема",
            "summary": "Пока без записей",
            "keywords": [],
            "dirty": True,
        },
    ]
    records = [
        {
            "uid": "r1",
            "label": "факт",
            "summary": "Определение матрицы",
            "text": "Матрица — таблица чисел.",
            "node_id": 3,
        },
        {
            "uid": "r2",
            "label": "закон",
            "summary": "Умножение матриц",
            "text": "Произведение матриц определяется через сумму произведений.",
            "node_id": 4,
        },
        {
            "uid": "r3",
            "label": "умение",
            "summary": "Умножать матрицы",
            "text": "Чтобы умножить матрицы, сложите произведения строк на столбцы.",
            "node_id": 4,
        },
        {
            "uid": "r4",
            "label": "факт",
            "summary": "Объединение множеств",
            "text": "Объединение содержит элементы обоих множеств.",
            "node_id": 6,
        },
    ]
    journals = [
        {
            "journal_id": 1,
            "sha256": "1" * 64,
            "path": "data/journal.jsonl",
            "imported_at": "2026-01-01T00:00:00Z",
            "records_total": 5,
            "records_new": 4,
            "records_dup": 1,
            "status": "done",
        },
        {
            "journal_id": 2,
            "sha256": "2" * 64,
            "path": "data_extra/journal.jsonl",
            "imported_at": "2026-01-02T00:00:00Z",
            "records_total": 1,
            "records_new": 1,
            "records_dup": 0,
            "status": "done",
        },
    ]
    occurrences = [
        {"journal_id": 1, "source_id": "E1", "uid": "r1", "doc": "docA.pdf", "block_id": "B1", "heading_path": ["Глава 1"], "char_start": 0, "char_end": 10, "line_start": 1, "line_end": 2},
        {"journal_id": 1, "source_id": "E2", "uid": "r2", "doc": "docA.pdf", "block_id": "B2", "heading_path": ["Глава 2"]},
        {"journal_id": 1, "source_id": "E3", "uid": "r3", "doc": "docA.pdf", "block_id": "B2"},
        {"journal_id": 1, "source_id": "E4", "uid": "r4", "doc": "docB.pdf", "block_id": "B3"},
        {"journal_id": 2, "source_id": "E1", "uid": "r2", "doc": "docB.pdf", "block_id": "B9"},
    ]
    return make_kb(nodes=nodes, records=records, journals=journals, occurrences=occurrences)


def test_analyze_database_metrics(sample_kb):
    data = analytics.analyze_database(sample_kb)
    o = data["overview"]
    assert o["records"] == 4
    assert o["occurrences"] == 5
    assert o["journals"] == 2
    assert o["nodes"] == 7
    assert o["leaves"] == 4
    assert o["internal_nodes"] == 3
    assert o["max_depth"] == 2
    assert o["unplaced"] == 0
    assert o["labels"] == {"факт": 2, "закон": 1, "умение": 1}
    assert o["duplicate_records"] == 1
    assert o["empty_nodes"] == 1
    assert o["dirty_nodes"] == 1
    assert o["docs"] == 2
    assert o["top_topics"] == 3
    assert o["multi_doc_topics"] == 1
    assert o["root_id"] == 1
    assert o["schema_version"] == "1"

    labels = {item["label"]: item for item in data["labels"]}
    assert labels["факт"]["count"] == 2 and labels["факт"]["share"] == 50.0
    assert labels["закон"]["share"] == 25.0

    topics = {item["node_id"]: item for item in data["top_topics"]}
    assert [item["node_id"] for item in data["top_topics"]] == [2, 5, 7]
    matrices = topics[2]
    assert matrices["subtree_total"] == 3
    assert matrices["labels"] == {"факт": 1, "закон": 1, "умение": 1}
    assert matrices["share"] == 75.0
    assert matrices["children_count"] == 2
    assert matrices["leaves"] == 2
    assert matrices["docs_count"] == 2
    assert matrices["multi_doc"] is True
    assert matrices["docs"] == ["docA.pdf", "docB.pdf"]
    assert [child["node_id"] for child in matrices["children"]] == [3, 4]

    sets = topics[5]
    assert sets["subtree_total"] == 1 and sets["multi_doc"] is False
    assert sets["docs"] == ["docB.pdf"]
    empty = topics[7]
    assert empty["subtree_total"] == 0 and empty["share"] == 0.0

    depth = {item["depth"]: item for item in data["depth_distribution"]}
    assert depth[0]["nodes"] == 1 and depth[0]["direct_records"] == 0
    assert depth[1]["nodes"] == 3 and depth[1]["leaves"] == 1
    assert depth[1]["direct_records"] == 0
    assert depth[2]["nodes"] == 3 and depth[2]["leaves"] == 3
    assert depth[2]["direct_records"] == 4
    assert depth[2]["labels"] == {"факт": 2, "закон": 1, "умение": 1}

    hist = {item["bucket"]: item["count"] for item in data["leaf_histogram"]}
    assert hist == {"0": 1, "1–2": 3, "3–5": 0, "6–10": 0, "11–20": 0, "21+": 0}
    ls = data["leaf_stats"]
    assert ls["count"] == 4 and ls["min"] == 0 and ls["max"] == 2
    assert ls["avg"] == 1.0 and ls["median"] == 1.0 and ls["empty"] == 1
    assert [item["node_id"] for item in ls["top"][:1]] == [4]

    assert o["concentration"]["top1"] == 75.0
    assert o["concentration"]["top3"] == 100.0

    assert [item["doc"] for item in data["documents"]] == ["docA.pdf", "docB.pdf"]
    doc_a = data["documents"][0]
    assert doc_a["occurrences"] == 3 and doc_a["records"] == 3
    assert doc_a["labels"] == {"факт": 1, "закон": 1, "умение": 1}
    assert doc_a["journals"] == [1]
    doc_b = data["documents"][1]
    assert doc_b["occurrences"] == 2 and doc_b["records"] == 2
    assert doc_b["journals"] == [1, 2]

    assert len(data["journals"]) == 2
    assert data["journals"][0]["occurrences"] == 4
    assert data["journals"][0]["docs"] == 2
    assert data["journals"][1]["occurrences"] == 1

    assert len(data["duplicates"]) == 1
    dup = data["duplicates"][0]
    assert dup["uid"] == "r2" and dup["occurrences"] == 2
    assert dup["docs"] == ["docA.pdf", "docB.pdf"]
    assert dup["node_id"] == 4 and dup["node_title"] == "Операции"

    assert [node["node_id"] for node in data["dirty_nodes"]] == [7]
    assert [node["node_id"] for node in data["empty_nodes"]] == [7]
    assert data["check"] == {"ok": True, "issues": []}
    assert data["db"]["schema_version"] == "1"

    # node hierarchy payload for the tree UI
    nodes = {item["node_id"]: item for item in data["nodes"]}
    assert nodes[1]["children"] == [2, 5, 7]
    assert nodes[2]["subtree"]["total"] == 3
    assert nodes[2]["is_leaf"] is False
    assert nodes[3]["subtree"]["total"] == 1
    assert nodes[3]["top_topic_id"] == 2
    assert nodes[1]["top_topic_id"] is None
    assert nodes[4]["direct"] == {"total": 2, "факт": 0, "закон": 1, "умение": 1}
    assert nodes[2]["direct"]["total"] == 0
    assert nodes[4]["top_topic_id"] == 2


def test_quick_overview_and_errors(sample_kb, tmp_path):
    quick = analytics.quick_overview(sample_kb)
    assert quick["records"] == 4
    assert quick["occurrences"] == 5
    assert quick["nodes"] == 7
    assert quick["leaves"] == 4
    assert quick["max_depth"] == 2
    assert quick["labels"]["факт"] == 2

    with pytest.raises(analytics.AnalyticsError):
        analytics.analyze_database(tmp_path / "missing.db")
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    with pytest.raises(analytics.AnalyticsError):
        analytics.quick_overview(empty)


def test_check_database_detects_problems(sample_kb):
    assert analytics.check_database(sample_kb) == []

    conn = sqlite3.connect(sample_kb)
    try:
        conn.execute("UPDATE records_fts SET summary = 'испорчено' WHERE uid = 'r1'")
        conn.execute("UPDATE nodes SET parent_id = 999 WHERE node_id = 3")
        conn.commit()
    finally:
        conn.close()
    issues = analytics.check_database(sample_kb)
    assert any("broken parent_id" in issue for issue in issues)
    assert any("records_fts: content mismatch" in issue for issue in issues)
    without_fts = analytics.check_database(sample_kb, include_fts=False)
    assert any("broken parent_id" in issue for issue in without_fts)
    assert not any("records_fts" in issue for issue in without_fts)


def test_search_and_viewers(sample_kb):
    found = analytics.search_database(sample_kb, "умнож", limit=10)
    assert [node["node_id"] for node in found["nodes"]] == [4]
    assert found["nodes"][0]["title"] == "Операции"
    assert "умножение" in found["nodes"][0]["keywords"]
    assert {record["uid"] for record in found["records"]} == {"r2", "r3"}
    assert all(record["node_id"] == 4 for record in found["records"])

    filtered = analytics.search_database(sample_kb, "умнож", limit=10, label="закон")
    assert [record["uid"] for record in filtered["records"]] == ["r2"]

    empty = analytics.search_database(sample_kb, "нетакогослова", limit=10)
    assert empty["nodes"] == [] and empty["records"] == []
    no_tokens = analytics.search_database(sample_kb, "a", limit=10)
    assert no_tokens["nodes"] == [] and no_tokens["records"] == []

    details = analytics.node_details(sample_kb, 2)
    assert details["node"]["title"] == "Матрицы"
    assert details["node"]["keywords"] == ["матрицы"]
    assert details["node"]["counts"] == {"total": 3, "факт": 1, "закон": 1, "умение": 1}
    assert [item["title"] for item in details["path"]] == ["Корпус", "Матрицы"]
    assert [child["node_id"] for child in details["children"]] == [3, 4]
    assert details["children"][0]["counts"]["total"] == 1
    assert details["records"] == [] and details["direct_records_total"] == 0

    leaf = analytics.node_details(sample_kb, 4)
    assert [record["uid"] for record in leaf["records"]] == ["r2", "r3"]
    assert leaf["records"][0]["text"].startswith("Произведение")
    assert leaf["direct_records_total"] == 2
    with pytest.raises(analytics.AnalyticsError):
        analytics.node_details(sample_kb, 999)

    record = analytics.record_details(sample_kb, "r2")
    assert record["record"]["label"] == "закон"
    assert record["node"]["node_id"] == 4
    assert [item["title"] for item in record["path"]] == ["Корпус", "Матрицы", "Операции"]
    assert [occ["doc"] for occ in record["occurrences"]] == ["docA.pdf", "docB.pdf"]
    assert record["occurrences"][0]["heading_path"] == ["Глава 2"]
    assert record["occurrences"][0]["journal_path"] == "data/journal.jsonl"
    assert len(record["occurrences"]) == 2
    with pytest.raises(analytics.AnalyticsError):
        analytics.record_details(sample_kb, "missing")
