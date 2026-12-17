from __future__ import annotations

import sqlite3

import pytest

from source.kb.schema import LABELS, record_uid
from source.kb.store import Store, StoreError


@pytest.fixture
def store(tmp_path):
    db = Store.create(tmp_path / "kb.sqlite")
    try:
        yield db
    finally:
        db.close()


def add_journal(store: Store, sha: str = "sha-1", path: str = "j.jsonl") -> int:
    return store.begin_journal(sha, path)


def add_record(
    store: Store,
    journal_id: int,
    source_id: str,
    text: str,
    *,
    label: str = "факт",
    summary: str | None = None,
    **kwargs,
):
    if summary is None:
        summary = text
    uid = record_uid(text, label)
    inserted = store.insert_record_if_new(uid, label, summary, text)
    occurrence_inserted = store.insert_occurrence(
        journal_id, source_id, uid, **kwargs
    )
    return uid, inserted, occurrence_inserted


# --------------------------------------------------------------- create/open
def test_create_refuses_existing_file(tmp_path):
    db_path = tmp_path / "kb.sqlite"
    with Store.create(db_path) as store:
        assert store.get_meta("schema_version") == "1"
    with pytest.raises(StoreError):
        Store.create(db_path)


def test_create_sets_default_meta(tmp_path):
    with Store.create(tmp_path / "kb.sqlite") as store:
        assert store.get_meta("schema_version") == "1"
        assert store.get_meta("leaf_cap") == "20"
        assert store.get_meta("max_depth") == "4"
        assert store.get_meta("kb_prompt_version") == ""
        assert store.get_meta("llm_model") == ""
        assert store.get_meta("created_at")


def test_create_meta_overrides(tmp_path):
    with Store.create(
        tmp_path / "kb.sqlite", meta={"leaf_cap": "5", "custom": "x"}
    ) as store:
        assert store.get_meta("leaf_cap") == "5"
        assert store.get_meta("custom") == "x"


def test_open_missing_raises(tmp_path):
    with pytest.raises(StoreError):
        Store.open(tmp_path / "missing.sqlite")


def test_open_rejects_non_database(tmp_path):
    bad = tmp_path / "bad.sqlite"
    bad.write_text("not a database", encoding="utf-8")
    with pytest.raises(StoreError):
        Store.open(bad)


def test_open_rejects_wrong_schema_version(tmp_path):
    db_path = tmp_path / "kb.sqlite"
    with Store.create(db_path) as store:
        store.set_meta("schema_version", "999")
    with pytest.raises(StoreError):
        Store.open(db_path)


def test_open_readonly_allows_reads_and_rejects_writes(tmp_path):
    db_path = tmp_path / "kb.sqlite"
    with Store.create(db_path) as store:
        jid = add_journal(store)
        add_record(store, jid, "E000001", "Текст записи")
    with Store.open(db_path, readonly=True) as ro:
        assert ro.overview()["records"] == 1
        with pytest.raises(sqlite3.Error):
            ro.set_meta("x", "y")
    with Store.open(db_path) as rw:
        assert rw.overview()["records"] == 1


def test_transaction_rolls_back_on_error(store):
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.set_meta("rolled_back", "1")
            raise RuntimeError("boom")
    assert store.get_meta("rolled_back") is None


def test_nested_transaction_savepoint_rollback(store):
    with store.transaction():
        store.set_meta("outer", "1")
        with pytest.raises(RuntimeError):
            with store.transaction():
                store.set_meta("inner", "1")
                raise RuntimeError("boom")
        store.set_meta("after", "1")
    assert store.get_meta("outer") == "1"
    assert store.get_meta("after") == "1"
    assert store.get_meta("inner") is None


def test_meta_get_set_many(store):
    assert store.get_meta("missing") is None
    assert store.get_meta("missing", "def") == "def"
    store.set_meta("a", "1")
    store.set_meta("a", "2")
    store.set_meta_many({"b": "3", "c": "4"})
    assert store.get_meta("a") == "2"
    assert store.get_meta("b") == "3"
    assert store.get_meta("c") == "4"


# ------------------------------------------------------ journals/records/occ
def test_journal_lifecycle_and_reset(store):
    jid = store.begin_journal("sha-x", "a.jsonl")
    journal = store.journal(jid)
    assert journal["status"] == "importing"
    assert journal["sha256"] == "sha-x"
    assert journal["records_total"] == 0
    assert store.journal_by_sha("sha-x")["journal_id"] == jid
    assert store.journal_by_sha("nope") is None
    assert store.journal(9999) is None

    uid, _, _ = add_record(store, jid, "E000001", "Запись для сброса")
    assert len(store.occurrences(uid)) == 1
    store.finish_journal(jid, records_total=1, records_new=1, records_dup=0)
    assert store.journal(jid)["status"] == "done"

    # begin_journal on the same sha resets it and drops its occurrences.
    jid2 = store.begin_journal("sha-x", "b.jsonl")
    assert jid2 == jid
    reset = store.journal(jid)
    assert reset["status"] == "importing"
    assert reset["path"] == "b.jsonl"
    assert reset["records_total"] == 0
    assert store.occurrences(uid) == []


def test_discard_journal_removes_journal_and_orphans_only(store):
    jid1 = add_journal(store, "sha-1", "a.jsonl")
    uid_shared, _, _ = add_record(store, jid1, "E1", "Общая запись")
    uid_keep, _, _ = add_record(store, jid1, "E2", "Только первый")
    store.finish_journal(jid1, records_total=2, records_new=2, records_dup=0)

    jid2 = add_journal(store, "sha-2", "b.jsonl")
    uid_again, inserted, occ = add_record(store, jid2, "E1", "Общая запись")
    assert uid_again == uid_shared
    assert inserted is False and occ is True
    uid_orphan, inserted2, occ2 = add_record(store, jid2, "E2", "Только второй")
    assert inserted2 is True and occ2 is True

    removed = store.discard_journal(jid2)
    assert removed == 1
    assert store.journal(jid2) is None
    assert store.journal_by_sha("sha-2") is None
    assert store.record(uid_orphan) is None
    assert store.find_records("второй") == []
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM records_fts WHERE uid = ?", (uid_orphan,)
        ).fetchone()[0]
        == 0
    )
    assert store.record(uid_shared) is not None
    assert store.record(uid_keep) is not None
    assert [o["journal_id"] for o in store.occurrences(uid_shared)] == [jid1]
    assert [o["journal_id"] for o in store.occurrences(uid_keep)] == [jid1]
    assert store.overview()["records"] == 2
    assert store.overview()["occurrences"] == 2
    assert store.overview()["journals"] == 1
    assert store.check() == []

    # Discarding a missing journal is a no-op and reports no orphans.
    assert store.discard_journal(9999) == 0
    assert store.check() == []


def test_insert_record_if_new_dedup_and_fts(store):
    jid = add_journal(store)
    uid1, inserted1, occ1 = add_record(
        store, jid, "E000001", "Собственность на землю", summary="Земля"
    )
    uid2, inserted2, occ2 = add_record(
        store, jid, "E000002", "Собственность на землю!", summary="Другое"
    )
    assert uid1 == uid2
    assert inserted1 is True
    assert inserted2 is False
    assert occ1 is True
    assert occ2 is True
    # A duplicate source_id is ignored by INSERT OR IGNORE.
    assert store.insert_occurrence(jid, "E000001", uid1) is False

    rec = store.record(uid1)
    assert rec == {
        "uid": uid1,
        "label": "факт",
        "summary": "Земля",
        "text": "Собственность на землю",
    }
    found = store.find_records("собственность")
    assert [item["uid"] for item in found] == [uid1]
    assert found[0]["node_id"] is None


def test_occurrences_order_and_heading_path(store):
    jid1 = add_journal(store, "sha-1", "a.jsonl")
    jid2 = add_journal(store, "sha-2", "b.jsonl")
    uid, _, _ = add_record(
        store,
        jid2,
        "E000001",
        "Одна и та же запись",
        heading_path=["Глава", "Раздел"],
        doc="doc2.pdf",
        block_id="b2",
        char_start=5,
        char_end=10,
        line_start=2,
        line_end=3,
        run_id="r1",
        prompt_version="1",
        created_at="2026-01-01",
    )
    add_record(store, jid1, "E000002", "Одна и та же запись", doc="doc1.pdf")

    occs = store.occurrences(uid)
    assert [(o["journal_id"], o["source_id"]) for o in occs] == [
        (jid1, "E000002"),
        (jid2, "E000001"),
    ]
    second = occs[1]
    assert second["heading_path"] == ["Глава", "Раздел"]
    assert second["doc"] == "doc2.pdf"
    assert second["block_id"] == "b2"
    assert (second["char_start"], second["char_end"]) == (5, 10)
    assert (second["line_start"], second["line_end"]) == (2, 3)
    assert second["run_id"] == "r1"
    assert second["prompt_version"] == "1"
    assert second["created_at"] == "2026-01-01"

    assert [o["journal_id"] for o in store.iter_occurrences(jid1)] == [jid1]
    assert len(list(store.iter_occurrences())) == 2
    records = list(store.iter_records())
    assert len(records) == 1
    assert set(records[0]) == {"uid", "label", "summary", "text"}


def test_unplaced_records_primary_occurrence_and_ordering(store):
    jid1 = add_journal(store, "sha-1", "a.jsonl")
    jid2 = add_journal(store, "sha-2", "b.jsonl")
    uid_a, _, _ = add_record(
        store, jid2, "E000001", "Запись A", doc="late.pdf",
        heading_path=["Глава"], block_id="ba",
    )
    add_record(store, jid1, "E000002", "Запись A", doc="early.pdf")

    unplaced = store.unplaced_records()
    assert [u["uid"] for u in unplaced] == [uid_a]
    item = unplaced[0]
    assert set(item) == {
        "uid", "label", "summary", "text", "doc", "heading_path",
        "journal_id", "source_id", "block_id",
    }
    # Primary occurrence is min(journal_id, source_id) -> jid1/E000002.
    assert item["journal_id"] == jid1
    assert item["source_id"] == "E000002"
    assert item["doc"] == "early.pdf"
    assert item["heading_path"] == []

    uid_b, _, _ = add_record(
        store, jid2, "E000002", "Запись B", heading_path=["A", "B"]
    )
    ordered = store.unplaced_records()
    assert [(u["journal_id"], u["source_id"]) for u in ordered] == [
        (jid1, "E000002"),
        (jid2, "E000002"),
    ]
    assert ordered[1]["uid"] == uid_b
    assert ordered[1]["heading_path"] == ["A", "B"]

    # Attaching removes from unplaced.
    root = store.create_node(parent_id=None, title="Корпус")
    store.attach_records(root, [uid_a])
    assert [u["uid"] for u in store.unplaced_records()] == [uid_b]


# ------------------------------------------------------------------- nodes
def test_create_node_paths_depths_and_children(store):
    root = store.create_node(parent_id=None, title="Корпус")
    child_a = store.create_node(
        parent_id=root, title="Право", summary="Сводка", keywords=["право", "закон"]
    )
    child_b = store.create_node(parent_id=root, title="Процесс")
    grand = store.create_node(parent_id=child_a, title="Собственность")

    assert store.get_node(root)["path"] == str(root)
    assert store.get_node(root)["depth"] == 0
    assert store.get_node(child_a)["path"] == f"{root}/{child_a}"
    assert store.get_node(child_a)["depth"] == 1
    assert store.get_node(child_a)["keywords"] == ["право", "закон"]
    assert store.get_node(child_b)["depth"] == 1
    assert store.get_node(grand)["path"] == f"{root}/{child_a}/{grand}"
    assert store.get_node(grand)["depth"] == 2
    assert store.get_node(9999) is None

    children = store.children(root)
    assert [c["node_id"] for c in children] == [child_a, child_b]
    assert store.children(grand) == []
    assert [n["node_id"] for n in store.top_nodes()] == [root]


def test_create_node_missing_parent_raises(store):
    with pytest.raises(StoreError):
        store.create_node(parent_id=999, title="X")


def test_update_node_partial_and_fts_sync(store):
    root = store.create_node(parent_id=None, title="Старое название", summary="old")
    assert store.find_nodes("старое")
    store.update_node(root, title="Новое название")
    node = store.get_node(root)
    assert node["title"] == "Новое название"
    assert node["summary"] == "old"
    assert node["keywords"] == []
    assert store.find_nodes("старое") == []
    assert [n["node_id"] for n in store.find_nodes("новое")] == [root]

    store.update_node(root, summary="Новая сводка", keywords=["ключ"])
    store.update_node(root, dirty=True)
    node = store.get_node(root)
    assert node["summary"] == "Новая сводка"
    assert node["keywords"] == ["ключ"]
    assert node["dirty"] == 1
    assert store.find_nodes("ключ")
    assert store.find_nodes("сводка")

    with pytest.raises(StoreError):
        store.update_node(9999, title="X")


def test_delete_node_subtree_leaves_records_unplaced(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    child = store.create_node(parent_id=root, title="Ветка")
    grand = store.create_node(parent_id=child, title="Лист")
    uid1, _, _ = add_record(store, jid, "E000001", "Запись один")
    uid2, _, _ = add_record(store, jid, "E000002", "Запись два")
    store.attach_records(child, [uid1])
    store.attach_records(grand, [uid2])

    store.delete_node(child)
    assert store.get_node(child) is None
    assert store.get_node(grand) is None
    assert store.get_node(root) is not None
    assert store.record_node(uid1) is None
    assert store.record_node(uid2) is None
    assert {u["uid"] for u in store.unplaced_records()} == {uid1, uid2}
    assert store.find_nodes("ветка") == []
    assert store.find_nodes("лист") == []
    # Deleting a missing node is a no-op.
    store.delete_node(9999)


def test_attach_move_and_node_records_order(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    first = store.create_node(parent_id=root, title="Первый")
    second = store.create_node(parent_id=root, title="Второй")

    uids = []
    for i in range(3):
        uid, _, _ = add_record(store, jid, f"E00000{i + 1}", f"Запись {i}")
        uids.append(uid)
    u1, u2, u3 = uids

    assert store.attach_records(first, [u1, u2]) == 2
    assert store.attach_records(first, [u2, u3]) == 2  # u2 already there
    assert store.attach_records(first, [u1, u1]) == 1  # duplicate input counts once

    records = store.node_records(first)
    assert [r["uid"] for r in records] == [u1, u2, u3]
    assert set(records[0]) == {"uid", "label", "summary"}
    with_text = store.node_records(first, include_text=True)
    assert with_text[0]["text"] == "Запись 0"

    # Move u1 to second: appended in second node's rowid order.
    assert store.attach_records(second, [u1]) == 1
    assert [r["uid"] for r in store.node_records(first)] == [u2, u3]
    assert [r["uid"] for r in store.node_records(second)] == [u1]
    assert store.record_node(u1)["node_id"] == second

    with pytest.raises(StoreError):
        store.attach_records(9999, [u1])
    with pytest.raises(StoreError):
        store.attach_records(first, ["no-such-uid"])


def test_path_nodes_labels_count_and_subtree_count(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    child = store.create_node(parent_id=root, title="Ветка")
    grand = store.create_node(parent_id=child, title="Лист")

    u_fact, _, _ = add_record(store, jid, "E1", "Факт один", label="факт")
    u_law, _, _ = add_record(store, jid, "E2", "Закон один", label="закон")
    u_skill, _, _ = add_record(store, jid, "E3", "Умение один", label="умение")
    u_law2, _, _ = add_record(store, jid, "E4", "Закон два", label="закон")
    store.attach_records(root, [u_fact])
    store.attach_records(child, [u_law])
    store.attach_records(grand, [u_skill, u_law2])

    assert [n["node_id"] for n in store.path_nodes(grand)] == [root, child, grand]
    assert store.path_nodes(9999) == []

    assert store.labels_count(grand) == {"факт": 0, "закон": 1, "умение": 1}
    assert store.labels_count(child) == {"факт": 0, "закон": 2, "умение": 1}
    assert store.labels_count(root) == {"факт": 1, "закон": 2, "умение": 1}
    assert store.subtree_count(root) == {
        "total": 4, "факт": 1, "закон": 2, "умение": 1,
    }
    assert store.subtree_count(grand) == {
        "total": 2, "факт": 0, "закон": 1, "умение": 1,
    }
    assert store.labels_count(9999) == {"факт": 0, "закон": 0, "умение": 0}
    assert set(store.labels_count(root)) == set(LABELS)


# --------------------------------------------------------------------- FTS
def test_find_nodes_and_records(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    law = store.create_node(
        parent_id=root,
        title="Право собственности",
        summary="Земельные отношения",
        keywords=["земля", "имущество"],
    )
    store.create_node(parent_id=root, title="Налоговое право")

    u1, _, _ = add_record(
        store, jid, "E1", "Собственность на земельный участок",
        summary="Земельный участок", label="закон",
    )
    u2, _, _ = add_record(
        store, jid, "E2", "Договор аренды земли",
        summary="Аренда", label="факт",
    )
    store.attach_records(law, [u1])

    nodes = store.find_nodes("собственн")
    assert len(nodes) == 1
    assert nodes[0]["node_id"] == law
    assert nodes[0]["path"] == f"{root}/{law}"
    assert nodes[0]["keywords"] == ["земля", "имущество"]
    assert set(nodes[0]) == {
        "node_id", "title", "summary", "keywords", "path", "depth", "rank",
    }
    assert nodes[0]["rank"] <= 0  # bm25: smaller is better

    # Prefix + OR semantics across words.
    assert len(store.find_nodes("собств земел")) >= 1
    assert [n["node_id"] for n in store.find_nodes("налог")][0] != law
    assert store.find_nodes("собственн", limit=0) == []

    records = store.find_records("зем")
    found_uids = {r["uid"] for r in records}
    assert found_uids == {u1, u2}
    by_uid = {r["uid"]: r for r in records}
    assert by_uid[u1]["node_id"] == law
    assert by_uid[u2]["node_id"] is None
    assert set(by_uid[u1]) == {"uid", "label", "summary", "rank", "node_id"}

    only_law = store.find_records("зем", label="закон")
    assert [r["uid"] for r in only_law] == [u1]
    assert store.find_records("зем", limit=1) and len(
        store.find_records("зем", limit=1)
    ) == 1


@pytest.mark.parametrize("query", ["", "   ", "!!!", "--- ...", "я", "a", "*"])
def test_find_empty_or_garbage_query(store, query):
    jid = add_journal(store)
    store.create_node(parent_id=None, title="Право")
    add_record(store, jid, "E1", "Право")
    assert store.find_nodes(query) == []
    assert store.find_records(query) == []


def test_find_invalid_fts_syntax_returns_empty(store):
    store.create_node(parent_id=None, title="Право")
    # Tokens are restricted, so this is tokenized to the words AND/OR; even if
    # FTS rejects the resulting expression it must not raise.
    assert isinstance(store.find_nodes('" AND ( OR *'), list)
    assert isinstance(store.find_records('" AND ( OR *'), list)


def test_find_malformed_fts_expression_returns_empty(store, monkeypatch):
    import source.kb.store as store_module

    store.create_node(parent_id=None, title="Право")
    jid = add_journal(store)
    add_record(store, jid, "E1", "Право")
    for bad in ('"unterminated', "AND ( OR *"):
        monkeypatch.setattr(
            store_module, "_fts_expression", lambda _q, bad=bad: bad
        )
        assert store.find_nodes("право") == []
        assert store.find_records("право") == []


def test_find_operator_words_are_literal_quoted_tokens(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Логика")
    child = store.create_node(parent_id=root, title="Оператор AND и OR")
    u1, _, _ = add_record(
        store, jid, "E1", "A AND B OR C NOT D", summary="Булева логика"
    )
    u2, _, _ = add_record(
        store, jid, "E2", "Обычный текст без операторов", summary="Прочее"
    )

    assert [n["node_id"] for n in store.find_nodes("AND")] == [child]
    assert [n["node_id"] for n in store.find_nodes("OR")] == [child]
    assert store.find_nodes("NOT") == []

    for query in ("AND", "OR", "NOT", '"AND"', "AND OR NOT", "and"):
        found = {r["uid"] for r in store.find_records(query)}
        assert u1 in found, query
        assert u2 not in found, query
    assert {r["uid"] for r in store.find_records("логика")} == {u1}
    assert {r["uid"] for r in store.find_records("обычн")} == {u2}


def test_find_does_not_mask_non_fts_database_errors(store):
    store.create_node(parent_id=None, title="Право")
    store.conn.execute("DROP TABLE nodes_fts")
    store.conn.execute("DROP TABLE records_fts")
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        store.find_nodes("право")
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        store.find_records("право")


def test_nodes_fts_rowid_delete_and_update(store):
    root = store.create_node(parent_id=None, title="Корпус")
    child = store.create_node(parent_id=root, title="Право собственности")
    grand = store.create_node(parent_id=child, title="Земля")

    def fts_rows():
        return [
            (int(row[0]), int(row[1]))
            for row in store.conn.execute(
                "SELECT rowid, node_id FROM nodes_fts ORDER BY rowid"
            )
        ]

    assert fts_rows() == [(root, root), (child, child), (grand, grand)]

    store.update_node(child, title="Новое право", summary="Сводка")
    assert fts_rows() == [(root, root), (child, child), (grand, grand)]
    assert store.find_nodes("собственн") == []
    assert [n["node_id"] for n in store.find_nodes("новое")] == [child]
    assert [n["node_id"] for n in store.find_nodes("земля")] == [grand]

    store.delete_node(child)
    assert fts_rows() == [(root, root)]
    assert store.find_nodes("новое") == []
    assert store.find_nodes("земля") == []
    assert store.check() == []


def test_fts_sync_all_after_direct_sql_edits(store):
    jid = add_journal(store)
    root = store.create_node(
        parent_id=None, title="Старый заголовок", summary="старое"
    )
    extra = store.create_node(parent_id=root, title="Лишний узел")
    uid, _, _ = add_record(
        store, jid, "E1", "Старый текст", summary="Старая сводка"
    )

    store.conn.execute(
        "UPDATE nodes SET title = 'Новый заголовок' WHERE node_id = ?", (root,)
    )
    store.conn.execute(
        "UPDATE records SET summary = 'Новая сводка', text = 'Новый текст' "
        "WHERE uid = ?",
        (uid,),
    )
    store.conn.execute("DELETE FROM nodes WHERE node_id = ?", (extra,))
    issues = store.check()
    assert any("nodes_fts" in issue for issue in issues)
    assert any("records_fts" in issue for issue in issues)

    store.fts_sync_all()
    assert store.check() == []
    rows = [
        (int(row[0]), int(row[1]))
        for row in store.conn.execute(
            "SELECT rowid, node_id FROM nodes_fts ORDER BY rowid"
        )
    ]
    assert rows == [(root, root)]
    assert [n["node_id"] for n in store.find_nodes("новый")] == [root]
    assert store.find_nodes("старый") == []
    assert store.find_nodes("лишний") == []
    assert [r["uid"] for r in store.find_records("новый")] == [uid]
    assert store.find_records("старый") == []


def test_fts_sync_all_rebuilds(store):
    jid = add_journal(store)
    root = store.create_node(
        parent_id=None, title="Корпус", summary="Все темы", keywords=["корпус"]
    )
    uid, _, _ = add_record(store, jid, "E1", "Уникальный текст записи")

    store.conn.execute("DELETE FROM nodes_fts")
    store.conn.execute("DELETE FROM records_fts")
    assert store.find_nodes("корпус") == []
    assert store.find_records("уникальный") == []
    assert any("nodes_fts" in issue for issue in store.check())
    assert any("records_fts" in issue for issue in store.check())

    store.fts_sync_all()
    assert [n["node_id"] for n in store.find_nodes("корпус")] == [root]
    assert [r["uid"] for r in store.find_records("уникальный")] == [uid]
    assert store.check() == []


# ------------------------------------------------------------------- cache
def test_cache_get_put(store):
    assert store.cache_get("k") is None
    store.cache_put("k", '{"a": 1}', model="m1")
    assert store.cache_get("k") == '{"a": 1}'
    store.cache_put("k", '{"a": 2}')
    assert store.cache_get("k") == '{"a": 2}'
    row = store.conn.execute(
        "SELECT model FROM llm_cache WHERE prompt_hash = 'k'"
    ).fetchone()
    assert row[0] == ""


# ---------------------------------------------------------------- overview
def test_overview_empty(store):
    overview = store.overview()
    assert overview == {
        "records": 0,
        "occurrences": 0,
        "journals": 0,
        "nodes": 0,
        "leaves": 0,
        "max_depth": 0,
        "unplaced": 0,
        "labels": {"факт": 0, "закон": 0, "умение": 0},
        "root_id": None,
        "schema_version": 1,
    }


def test_overview_counts(store):
    jid1 = add_journal(store, "sha-1", "a.jsonl")
    jid2 = add_journal(store, "sha-2", "b.jsonl")
    root = store.create_node(parent_id=None, title="Корпус")
    child = store.create_node(parent_id=root, title="Ветка")
    grand = store.create_node(parent_id=child, title="Лист")

    u1, _, _ = add_record(store, jid1, "E1", "Факт", label="факт")
    add_record(store, jid1, "E2", "Закон", label="закон")
    add_record(store, jid2, "E1", "Факт", label="факт")  # second occurrence
    u3, _, _ = add_record(store, jid2, "E3", "Умение", label="умение")
    store.attach_records(grand, [u1])

    overview = store.overview()
    assert overview["records"] == 3
    assert overview["occurrences"] == 4
    assert overview["journals"] == 2
    assert overview["nodes"] == 3
    assert overview["leaves"] == 1
    assert overview["max_depth"] == 2
    assert overview["unplaced"] == 2
    assert overview["labels"] == {"факт": 1, "закон": 1, "умение": 1}
    assert overview["root_id"] == root
    assert overview["schema_version"] == 1


# -------------------------------------------------------------------- check
def test_check_clean_db(store):
    assert store.check() == []
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    child = store.create_node(parent_id=root, title="Ветка")
    uid, _, _ = add_record(store, jid, "E1", "Текст")
    store.attach_records(child, [uid])
    assert store.check() == []


def test_check_flags_orphan_record_and_is_clean_once_removed(store):
    store.conn.execute(
        "INSERT INTO records(uid, label, summary, text) "
        "VALUES('ghost-uid', 'факт', 'ghost', 'ghost text')"
    )
    store.conn.execute(
        "INSERT INTO records_fts(uid, summary, text) "
        "VALUES('ghost-uid', 'ghost', 'ghost text')"
    )
    issues = store.check()
    assert len(issues) == 1
    assert "ghost-uid" in issues[0]
    assert "no occurrences" in issues[0]
    assert "без вхождений" in issues[0]

    store.conn.execute("DELETE FROM records_fts WHERE uid = 'ghost-uid'")
    store.conn.execute("DELETE FROM records WHERE uid = 'ghost-uid'")
    assert store.check() == []


def test_check_detects_wrong_path_and_depth(store):
    root = store.create_node(parent_id=None, title="Корпус")
    child = store.create_node(parent_id=root, title="Ветка")

    store.conn.execute(
        "UPDATE nodes SET path = 'bogus' WHERE node_id = ?", (child,)
    )
    issues = store.check()
    assert any("path" in issue and str(child) in issue for issue in issues)
    store.conn.execute(
        "UPDATE nodes SET path = ? WHERE node_id = ?",
        (f"{root}/{child}", child),
    )
    assert store.check() == []

    store.conn.execute(
        "UPDATE nodes SET depth = 5 WHERE node_id = ?", (child,)
    )
    issues = store.check()
    assert any("depth" in issue and str(child) in issue for issue in issues)
    store.conn.execute(
        "UPDATE nodes SET depth = 1 WHERE node_id = ?", (child,)
    )
    assert store.check() == []


def test_check_detects_multiple_roots(store):
    store.create_node(parent_id=None, title="Корпус")
    store.create_node(parent_id=None, title="Второй корень")
    issues = store.check()
    assert any("root" in issue for issue in issues)


def test_check_detects_fts_mismatches(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    uid, _, _ = add_record(store, jid, "E1", "Текст записи")

    store.conn.execute(
        "UPDATE nodes_fts SET title = 'Чужой заголовок' WHERE node_id = ?",
        (root,),
    )
    issues = store.check()
    assert any("nodes_fts" in issue and "mismatch" in issue for issue in issues)
    store.fts_sync_all()
    assert store.check() == []

    store.conn.execute("DELETE FROM records_fts WHERE uid = ?", (uid,))
    issues = store.check()
    assert any("records_fts" in issue and "missing" in issue for issue in issues)
    store.fts_sync_all()
    assert store.check() == []

    store.conn.execute(
        "INSERT INTO records_fts(uid, summary, text) VALUES('ghost', 's', 't')"
    )
    issues = store.check()
    assert any("records_fts" in issue and "extra" in issue for issue in issues)
    store.fts_sync_all()
    assert store.check() == []


def test_check_detects_broken_node_records(store):
    jid = add_journal(store)
    root = store.create_node(parent_id=None, title="Корпус")
    uid, _, _ = add_record(store, jid, "E1", "Текст")

    store.conn.execute("PRAGMA foreign_keys = OFF")
    try:
        store.conn.execute(
            "INSERT INTO node_records(node_id, uid) VALUES(9999, ?)", (uid,)
        )
    finally:
        store.conn.execute("PRAGMA foreign_keys = ON")
    issues = store.check()
    assert any("missing node" in issue for issue in issues)
    store.conn.execute("DELETE FROM node_records WHERE node_id = 9999")
    assert store.check() == []

    store.attach_records(root, [uid])
    store.conn.execute("PRAGMA foreign_keys = OFF")
    try:
        store.conn.execute(
            "UPDATE node_records SET uid = 'ghost-uid' WHERE node_id = ?", (root,)
        )
    finally:
        store.conn.execute("PRAGMA foreign_keys = ON")
    issues = store.check()
    assert any("missing record" in issue for issue in issues)
    store.conn.execute("DELETE FROM node_records WHERE node_id = ?", (root,))
    assert store.check() == []

    # Unplaced records are a state, not a violation.
    assert store.check() == []


def test_check_detects_broken_occurrences(store):
    jid = add_journal(store)
    uid, _, _ = add_record(store, jid, "E1", "Текст")
    store.conn.execute("PRAGMA foreign_keys = OFF")
    try:
        store.conn.execute(
            "INSERT INTO occurrences(journal_id, source_id, uid) "
            "VALUES(9999, 'X', ?)",
            (uid,),
        )
    finally:
        store.conn.execute("PRAGMA foreign_keys = ON")
    issues = store.check()
    assert any("missing journal" in issue for issue in issues)
    store.conn.execute("DELETE FROM occurrences WHERE journal_id = 9999")
    assert store.check() == []
