"""Offline tests for ``source.kb.build`` (no network, scripted FakeLLM)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from source.kb.build import (
    BuildResult,
    BuildStats,
    SplitStats,
    build_database,
    build_tree,
    refresh_dirty,
    split_oversized,
)
from source.kb.importer import ImportResult, import_journal
from source.kb.llm import CachedLLM, LLMError, LLMParseError, LLMUnavailable
from source.kb.prompts import ASSIGN_SCHEMA, SUMMARY_SCHEMA, TOPICS_SCHEMA
from source.kb.schema import record_uid
from source.kb.store import Store, StoreError


# --------------------------------------------------------------------------- #
# FakeLLM
# --------------------------------------------------------------------------- #


def parse_id_list(user: str, label: str) -> list[str]:
    """Extract the ids after a ``Все id тем: ...`` / ``Все id элементов: ...`` line."""

    for line in user.splitlines():
        stripped = line.strip()
        if stripped.startswith(label):
            rest = stripped[len(label):].strip().rstrip(".")
            if not rest or rest.startswith("("):
                return []
            return [part.strip() for part in rest.split(",") if part.strip()]
    return []


class FakeLLM:
    """Scriptable offline LLM double matching the ``chat_json`` protocol."""

    model = "fake"

    def __init__(
        self,
        *,
        topics: list[Any] | None = None,
        assignments: list[Any] | None = None,
        summaries: list[Any] | None = None,
    ) -> None:
        self.calls = 0
        self.topics_queue = list(topics or [])
        self.assign_queue = list(assignments or [])
        self.summary_queue = list(summaries or [])
        self.topic_prompts: list[str] = []
        self.assign_prompts: list[str] = []
        self.summary_prompts: list[str] = []
        self.prompts: list[tuple[dict, str]] = []

    @staticmethod
    def _next(queue: list[Any], default, user: str) -> Any:
        if queue:
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(user)
            return item
        return default(user)

    @staticmethod
    def default_topics(user: str) -> dict:
        if "от 5 до 15" in user or "верхний уровень" in user:
            topics = [
                {
                    "title": f"Тема {index}",
                    "summary": f"Сводка темы {index}",
                    "keywords": [f"ключ{index}", "наука", "знание"],
                }
                for index in range(1, 6)
            ]
        else:
            topics = [
                {
                    "title": "Подтема A",
                    "summary": "Первая подтема",
                    "keywords": ["альфа", "бета", "гамма"],
                },
                {
                    "title": "Подтема B",
                    "summary": "Вторая подтема",
                    "keywords": ["дельта", "эпсилон", "дзета"],
                },
            ]
        return {"topics": topics}

    @staticmethod
    def default_assign(user: str) -> dict:
        topic_ids = parse_id_list(user, "Все id тем:")
        item_ids = parse_id_list(user, "Все id элементов:")
        assignments = [
            {"id": item_id, "topic": topic_ids[index % len(topic_ids)]}
            for index, item_id in enumerate(item_ids)
        ]
        return {"assignments": assignments}

    @staticmethod
    def default_summary(user: str) -> dict:
        return {
            "summary": "Сводка узла по содержимому",
            "keywords": ["сводка", "тема", "знание"],
        }

    def chat_json(
        self, *, system: str, user: str, schema: dict, name: str = "result"
    ) -> Any:
        self.calls += 1
        self.prompts.append((schema, user))
        if schema is TOPICS_SCHEMA:
            self.topic_prompts.append(user)
            return self._next(self.topics_queue, self.default_topics, user)
        if schema is ASSIGN_SCHEMA:
            self.assign_prompts.append(user)
            return self._next(self.assign_queue, self.default_assign, user)
        if schema is SUMMARY_SCHEMA:
            self.summary_prompts.append(user)
            return self._next(self.summary_queue, self.default_summary, user)
        raise AssertionError(f"unexpected schema passed to FakeLLM: {schema!r}")


# --------------------------------------------------------------------------- #
# Journal / store helpers
# --------------------------------------------------------------------------- #


def record_line(
    index: int,
    *,
    text: str | None = None,
    label: str = "факт",
    summary: str | None = None,
    doc: str = "book.pdf",
    heading: Any = None,
) -> str:
    text_value = text if text is not None else f"Содержание записи номер {index}"
    summary_value = (
        summary if summary is not None else f"Краткая сводка номер {index}"
    )
    position: dict[str, Any] = {"doc": doc}
    if heading is not None:
        position["heading_path"] = (
            [heading] if isinstance(heading, str) else list(heading)
        )
    return json.dumps(
        {
            "id": f"E{index:06d}",
            "label": label,
            "summary": summary_value,
            "text": text_value,
            "position": position,
        },
        ensure_ascii=False,
    )


def write_journal(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_simple_journal(
    path: Path,
    count: int,
    *,
    unique_headings: bool = False,
    labels: tuple[str, ...] = ("факт", "закон", "умение"),
    prefix: str = "Запись",
) -> Path:
    labels_cycle = labels or ("факт",)
    lines = [
        record_line(
            index,
            text=f"{prefix} номер {index}: уникальное содержание",
            label=labels_cycle[(index - 1) % len(labels_cycle)],
            summary=f"Сводка {index}: {prefix} {index}",
            heading=f"Раздел {index}" if unique_headings else "Общий раздел",
        )
        for index in range(1, count + 1)
    ]
    return write_journal(path, lines)


def all_node_ids(store: Store) -> list[int]:
    rows = store.conn.execute("SELECT node_id FROM nodes ORDER BY node_id").fetchall()
    return [int(row[0]) for row in rows]


def attached_uid_multiset(store: Store) -> list[str]:
    uids: list[str] = []
    for node_id in all_node_ids(store):
        uids.extend(record["uid"] for record in store.node_records(node_id))
    return uids


@pytest.fixture
def store(tmp_path):
    with Store.create(tmp_path / "kb.sqlite") as db:
        yield db


# --------------------------------------------------------------------------- #
# build_tree: golden path
# --------------------------------------------------------------------------- #


def test_golden_build_tree(tmp_path, store):
    lines = [
        record_line(
            1,
            text="Уникальный кварцевыйкристалл найден в горах",
            label="факт",
            summary="Кристалл найден",
            heading="Глава 1",
        ),
        record_line(2, label="закон", heading="Глава 1"),
        record_line(3, label="умение", heading="Глава 1"),
        record_line(4, label="факт", heading="Глава 1"),
        record_line(5, label="закон", heading="Глава 1"),
        record_line(6, label="умение", heading="Глава 1"),
        record_line(7, label="факт", heading="Глава 2"),
        record_line(8, label="закон", heading="Глава 2"),
        record_line(9, label="умение", heading="Глава 2"),
        record_line(10, label="факт", heading="Глава 2"),
        record_line(11, label="закон", heading="Глава 2"),
        record_line(12, label="умение", heading="Глава 2"),
    ]
    path = write_journal(tmp_path / "journal.jsonl", lines)
    imported = import_journal(store, path)
    assert imported.records_total == 12

    fake = FakeLLM()
    stats = build_tree(
        store, fake, leaf_cap=20, max_depth=4, batch_size=60
    )

    assert stats.records == 12
    assert stats.units >= 1
    assert stats.topics == 2  # only two of five proposed topics got units
    assert stats.unresolved == 0
    assert stats.splits == 0
    assert stats.fallback_splits == 0
    assert stats.refreshed == 1  # only the root is dirty on the golden path
    assert stats.nodes_created == 3  # root + 2 non-empty topics

    overview = store.overview()
    assert overview["records"] == 12
    assert overview["unplaced"] == 0
    assert overview["nodes"] == 3
    assert overview["max_depth"] == 1
    assert overview["labels"] == {"факт": 4, "закон": 4, "умение": 4}
    assert stats.nodes_created == overview["nodes"]
    assert store.check() == []

    top = store.top_nodes()
    assert len(top) == 1
    root = top[0]
    assert root["title"] == "Корпус"
    assert root["depth"] == 0
    assert root["parent_id"] is None
    assert root["summary"]  # refreshed

    children = store.children(root["node_id"])
    assert len(children) == 2
    for child in children:
        assert child["depth"] == 1
        assert child["parent_id"] == root["node_id"]
        assert child["title"].startswith("Тема")
        assert child["summary"].startswith("Сводка темы")
        assert child["dirty"] == 0

    all_uids = {record["uid"] for record in store.iter_records()}
    attached = attached_uid_multiset(store)
    assert len(attached) == len(set(attached)) == 12
    assert set(attached) == all_uids
    for uid in all_uids:
        assert store.record_node(uid) is not None

    # FTS works for both records and nodes after build.
    found_records = store.find_records("кварцевыйкристалл")
    assert found_records and found_records[0]["uid"] == record_uid(
        "Уникальный кварцевыйкристалл найден в горах", "факт"
    )
    found_nodes = store.find_nodes("наука")
    assert found_nodes
    assert any(node["title"].startswith("Тема") for node in found_nodes)


def test_build_tree_refuses_non_empty_tree(tmp_path, store):
    line = record_line(1)
    path = write_journal(tmp_path / "journal.jsonl", [line])
    store.insert_record_if_new("uid-1", "факт", "s", "t")
    store.insert_occurrence(
        store.begin_journal("sha-1", "p"), "E1", "uid-1"
    )
    store.create_node(parent_id=None, title="Уже есть")
    # Import the real journal too; tree refusal must win regardless.
    import_journal(store, path)

    fake = FakeLLM()
    with pytest.raises(StoreError):
        build_tree(store, fake)
    assert fake.calls == 0


def test_build_tree_empty_unplaced_returns_empty_stats(store):
    fake = FakeLLM()
    stats = build_tree(store, fake)
    assert stats == BuildStats()
    assert fake.calls == 0
    assert store.top_nodes() == []
    assert store.overview()["nodes"] == 0


# --------------------------------------------------------------------------- #
# build_tree: leaf_cap splitting and max_depth
# --------------------------------------------------------------------------- #


def test_build_tree_splits_oversized_and_stops_at_max_depth(tmp_path, store):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 50, unique_headings=True
    )
    assert import_journal(store, path).records_total == 50

    fake = FakeLLM()
    stats = build_tree(
        store, fake, leaf_cap=5, max_depth=3, batch_size=7
    )

    assert stats.records == 50
    assert stats.unresolved == 0
    assert stats.topics == 5
    assert stats.splits >= 1
    assert stats.fallback_splits == 0
    assert stats.refreshed == 1  # non-fallback build only refreshes the root

    overview = store.overview()
    assert overview["unplaced"] == 0
    assert overview["records"] == 50
    assert overview["max_depth"] <= 3
    assert overview["max_depth"] == 3
    assert overview["nodes"] == stats.nodes_created
    assert store.check() == []

    for node_id in all_node_ids(store):
        node = store.get_node(node_id)
        records = store.node_records(node_id)
        children = store.children(node_id)
        if children:
            # Every split empties the parent.
            assert records == [], f"internal node {node_id} kept records"
        if node["depth"] < 3:
            assert len(records) <= 5, (
                f"node {node_id} at depth {node['depth']} has {len(records)}"
            )
        else:
            assert children == []
            assert node["depth"] == 3

    attached = attached_uid_multiset(store)
    all_uids = {record["uid"] for record in store.iter_records()}
    assert len(attached) == 50
    assert len(set(attached)) == 50
    assert set(attached) == all_uids


def test_build_tree_max_depth_one_keeps_records_in_topics(tmp_path, store):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 50, unique_headings=True
    )
    import_journal(store, path)
    fake = FakeLLM()
    stats = build_tree(store, fake, leaf_cap=5, max_depth=1)

    assert stats.splits == 0
    assert stats.nodes_created == 6
    assert stats.unresolved == 0
    assert store.overview()["max_depth"] == 1
    root = store.top_nodes()[0]
    topics = store.children(root["node_id"])
    assert len(topics) == 5
    for topic in topics:
        assert store.children(topic["node_id"]) == []
        assert len(store.node_records(topic["node_id"])) > 5
    assert len(attached_uid_multiset(store)) == 50
    assert store.check() == []


# --------------------------------------------------------------------------- #
# split_oversized direct tests
# --------------------------------------------------------------------------- #


def _prepared_parent(tmp_path, count: int):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = Store.create(tmp_path / "kb.sqlite")
    path = make_simple_journal(tmp_path / "journal.jsonl", count)
    import_journal(store, path)
    root_id = store.create_node(parent_id=None, title="Корпус")
    topic_id = store.create_node(parent_id=root_id, title="Тема")
    uids = [record["uid"] for record in store.iter_records()]
    store.attach_records(topic_id, uids)
    return store, root_id, topic_id, uids


def test_split_oversized_fallback_chunks(tmp_path):
    store, _root_id, topic_id, uids = _prepared_parent(tmp_path, 12)
    try:
        original_order = [
            rec["uid"] for rec in store.node_records(topic_id)
        ]
        assert original_order == uids

        fake = FakeLLM(
            topics=[LLMParseError("bad 1"), LLMParseError("bad 2")]
        )
        stats = SplitStats()
        returned = split_oversized(
            store,
            fake,
            topic_id,
            leaf_cap=5,
            max_depth=4,
            batch_size=4,
            stats=stats,
        )
        assert returned is stats
        assert len(fake.topic_prompts) == 2
        assert fake.assign_prompts == []
        assert fake.summary_prompts == []

        children = store.children(topic_id)
        assert [child["title"] for child in children] == [
            "Часть 1",
            "Часть 2",
            "Часть 3",
        ]
        assert [len(store.node_records(child["node_id"])) for child in children] == [
            5,
            5,
            2,
        ]
        for child in children:
            assert child["dirty"] == 1
            assert child["summary"] == ""
            assert child["keywords"] == []
        assert [
            rec["uid"] for rec in store.node_records(children[0]["node_id"])
        ] == original_order[:5]
        assert [
            rec["uid"] for rec in store.node_records(children[1]["node_id"])
        ] == original_order[5:10]
        assert [
            rec["uid"] for rec in store.node_records(children[2]["node_id"])
        ] == original_order[10:]

        assert store.node_records(topic_id) == []
        assert stats.fallback_splits == 1
        assert stats.splits == 1
        assert stats.nodes_created == 3
        assert stats.unresolved == 0
        assert store.check() == []
    finally:
        store.close()


def test_split_oversized_noop_within_cap_or_at_max_depth(tmp_path):
    store, _root_id, topic_id, _uids = _prepared_parent(tmp_path, 3)
    try:
        fake = FakeLLM()
        stats = split_oversized(
            store, fake, topic_id, leaf_cap=5, max_depth=4
        )
        assert stats == SplitStats()
        assert fake.calls == 0
        assert len(store.node_records(topic_id)) == 3
    finally:
        store.close()

    store2, _root2, topic2, _uids2 = _prepared_parent(tmp_path / "second", 10)
    try:
        # depth of topic2 is 1; max_depth=1 forbids splitting.
        fake2 = FakeLLM()
        stats2 = split_oversized(
            store2, fake2, topic2, leaf_cap=5, max_depth=1
        )
        assert stats2 == SplitStats()
        assert fake2.calls == 0
        assert len(store2.node_records(topic2)) == 10
    finally:
        store2.close()


def test_split_oversized_retry_then_success(tmp_path):
    store, _root_id, topic_id, _uids = _prepared_parent(tmp_path, 10)
    try:
        valid = {
            "topics": [
                {
                    "title": "Левая часть",
                    "summary": "Первая",
                    "keywords": ["a", "b", "c"],
                },
                {
                    "title": "Правая часть",
                    "summary": "Вторая",
                    "keywords": ["d", "e", "f"],
                },
            ]
        }
        fake = FakeLLM(topics=[LLMParseError("first bad"), valid])
        stats = split_oversized(
            store, fake, topic_id, leaf_cap=5, max_depth=2, batch_size=4
        )
        assert len(fake.topic_prompts) == 2
        assert stats.fallback_splits == 0
        assert stats.splits == 1
        assert stats.nodes_created == 2
        assert stats.unresolved == 0
        children = store.children(topic_id)
        assert [child["title"] for child in children] == [
            "Левая часть",
            "Правая часть",
        ]
        assert all(child["dirty"] == 0 for child in children)
        assert sum(
            len(store.node_records(child["node_id"])) for child in children
        ) == 10
        assert store.check() == []
    finally:
        store.close()


def test_split_oversized_single_topic_falls_back_to_chunks_no_chain(tmp_path):
    store, _root_id, topic_id, _uids = _prepared_parent(tmp_path, 12)
    try:
        single = {
            "topics": [
                {
                    "title": "Одна тема",
                    "summary": "Единственная",
                    "keywords": ["a", "b", "c"],
                }
            ]
        }
        fake = FakeLLM(topics=[single, single])
        stats = split_oversized(
            store, fake, topic_id, leaf_cap=5, max_depth=4, batch_size=4
        )

        assert len(fake.topic_prompts) == 2  # one retry, then fallback
        assert fake.assign_prompts == []
        assert stats.fallback_splits == 1
        assert stats.splits == 1
        assert stats.nodes_created == 3
        children = store.children(topic_id)
        assert [child["title"] for child in children] == [
            "Часть 1",
            "Часть 2",
            "Часть 3",
        ]
        for child in children:
            assert child["dirty"] == 1
            assert store.children(child["node_id"]) == []
        assert store.node_records(topic_id) == []
        assert store.overview()["max_depth"] == 2
        assert store.check() == []
    finally:
        store.close()


def test_split_oversized_deletes_empty_children(tmp_path):
    store, _root_id, topic_id, _uids = _prepared_parent(tmp_path, 10)
    try:
        proposal = {
            "topics": [
                {
                    "title": "Только эта",
                    "summary": "s1",
                    "keywords": ["a", "b", "c"],
                },
                {
                    "title": "Пустая 1",
                    "summary": "s2",
                    "keywords": ["d", "e", "f"],
                },
                {
                    "title": "Пустая 2",
                    "summary": "s3",
                    "keywords": ["g", "h", "i"],
                },
            ]
        }

        def assign_to_first(user: str) -> dict:
            topic_ids = parse_id_list(user, "Все id тем:")
            item_ids = parse_id_list(user, "Все id элементов:")
            return {
                "assignments": [
                    {"id": item_id, "topic": topic_ids[0]}
                    for item_id in item_ids
                ]
            }

        fake = FakeLLM(topics=[proposal], assignments=[assign_to_first])
        stats = split_oversized(
            store, fake, topic_id, leaf_cap=5, max_depth=2
        )
        children = store.children(topic_id)
        assert [child["title"] for child in children] == ["Только эта"]
        assert len(store.node_records(children[0]["node_id"])) == 10
        assert stats.nodes_created == 1  # empty children were removed
        assert stats.splits == 1
        assert stats.unresolved == 0
        assert store.check() == []
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# Topics fallback at top level
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "bad_response",
    [
        LLMParseError("cannot parse"),
        LLMError("server error"),
        {"topics": []},
        {"topics": "not-a-list"},
        {"topics": [{"summary": "без заголовка"}]},
        {"result": "wrong shape"},
    ],
)
def test_build_tree_topics_fallback(tmp_path, store, bad_response):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 4, unique_headings=True
    )
    import_journal(store, path)
    fake = FakeLLM(topics=[bad_response])
    stats = build_tree(store, fake, leaf_cap=20, max_depth=4)

    assert len(fake.topic_prompts) == 1  # top-level proposal is not retried
    assert stats.topics == 1
    assert stats.nodes_created == 2
    assert stats.unresolved == 1
    assert stats.refreshed == 2  # root + fallback topic

    root = store.top_nodes()[0]
    topics = store.children(root["node_id"])
    assert len(topics) == 1
    assert topics[0]["title"] == "Общее"
    assert topics[0]["dirty"] == 0  # refreshed afterwards
    assert topics[0]["summary"]
    assert len(store.node_records(topics[0]["node_id"])) == 4
    assert store.overview()["unplaced"] == 0
    assert store.check() == []


def test_build_tree_topics_single_topic_falls_back_to_obshee(tmp_path, store):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 4, unique_headings=True
    )
    import_journal(store, path)
    single = {
        "topics": [
            {
                "title": "Одна тема",
                "summary": "Сводка",
                "keywords": ["a", "b", "c"],
            }
        ]
    }
    fake = FakeLLM(topics=[single])
    stats = build_tree(store, fake, leaf_cap=20, max_depth=4)

    assert len(fake.topic_prompts) == 1  # top-level proposal is not retried
    assert stats.topics == 1
    assert stats.nodes_created == 2
    assert stats.unresolved == 1
    assert stats.fallback_splits == 0
    root = store.top_nodes()[0]
    topics = store.children(root["node_id"])
    assert [topic["title"] for topic in topics] == ["Общее"]
    assert len(store.node_records(topics[0]["node_id"])) == 4
    assert store.overview()["unplaced"] == 0
    assert store.check() == []


def test_build_tree_topics_duplicate_normalized_titles_fall_back(
    tmp_path, store
):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 4, unique_headings=True
    )
    import_journal(store, path)
    duplicate = {
        "topics": [
            {"title": "Тема A", "summary": "1", "keywords": ["a", "b", "c"]},
            {"title": "§ 3. Тема A", "summary": "2", "keywords": ["d", "e", "f"]},
            {"title": "Тема B", "summary": "3", "keywords": ["g", "h", "i"]},
            {"title": "Тема C", "summary": "4", "keywords": ["j", "k", "l"]},
            {"title": "Тема D", "summary": "5", "keywords": ["m", "n", "o"]},
        ]
    }
    fake = FakeLLM(topics=[duplicate])
    stats = build_tree(store, fake, leaf_cap=20, max_depth=4)

    assert stats.topics == 1
    assert stats.unresolved == 1
    root = store.top_nodes()[0]
    topics = store.children(root["node_id"])
    assert [topic["title"] for topic in topics] == ["Общее"]
    assert store.check() == []


# --------------------------------------------------------------------------- #
# Assignment retry / validation
# --------------------------------------------------------------------------- #


def _five_top_topics() -> dict:
    return {
        "topics": [
            {
                "title": f"Тема {index}",
                "summary": f"Сводка {index}",
                "keywords": [f"ключ{index}", "наука", "знание"],
            }
            for index in range(1, 6)
        ]
    }


def test_build_tree_assignment_retry_missing_unknown_duplicate(tmp_path, store):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 4, unique_headings=True
    )
    import_journal(store, path)
    uids = [record["uid"] for record in store.iter_records()]
    assert len(uids) == 4

    def second_attempt(user: str) -> dict:
        topic_ids = parse_id_list(user, "Все id тем:")
        return {
            "assignments": [
                {"id": "U000001", "topic": topic_ids[1]},
                {"id": "U000002", "topic": "99999"},  # unknown topic
                {"id": "U000003", "topic": topic_ids[1]},
                {"id": "U000003", "topic": topic_ids[0]},  # duplicate: first wins
                # U000004 missing
            ]
        }

    fake = FakeLLM(
        topics=[_five_top_topics()],
        assignments=[LLMParseError("invalid"), second_attempt],
    )
    stats = build_tree(store, fake, leaf_cap=20, max_depth=2)

    assert stats.topics == 2
    assert stats.unresolved == 2  # unknown topic + missing assignment
    assert stats.nodes_created == 3
    assert len(fake.assign_prompts) == 2  # one retry

    root = store.top_nodes()[0]
    children = store.children(root["node_id"])
    assert len(children) == 2
    first, second = children[0], children[1]

    assert store.record_node(uids[0])["node_id"] == second["node_id"]
    assert store.record_node(uids[1])["node_id"] == first["node_id"]
    assert store.record_node(uids[2])["node_id"] == second["node_id"]
    assert store.record_node(uids[3])["node_id"] == first["node_id"]
    assert store.overview()["unplaced"] == 0
    assert store.check() == []


def test_build_tree_assignment_invalid_twice_falls_back_to_first(tmp_path, store):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 3, unique_headings=True
    )
    import_journal(store, path)
    fake = FakeLLM(
        topics=[_five_top_topics()],
        assignments=[LLMParseError("bad"), {"assignments": "nope"}],
    )
    stats = build_tree(store, fake, leaf_cap=20, max_depth=2)

    assert len(fake.assign_prompts) == 2
    assert stats.unresolved == 3
    root = store.top_nodes()[0]
    children = store.children(root["node_id"])
    # Every unit fell back to the first topic; the four empty proposals are
    # pruned at the end of build_tree.
    assert stats.topics == 1
    assert len(children) == 1
    first = children[0]
    assert len(store.node_records(first["node_id"])) == 3
    assert store.overview()["unplaced"] == 0
    assert store.check() == []


def test_build_tree_assignment_semantic_invalid_retried_then_valid(
    tmp_path, store
):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 4, unique_headings=True
    )
    import_journal(store, path)

    def partial_invalid(user: str) -> dict:
        topic_ids = parse_id_list(user, "Все id тем:")
        item_ids = parse_id_list(user, "Все id элементов:")
        return {
            "assignments": [
                {"id": item_ids[0], "topic": topic_ids[1]},
                {"id": item_ids[1], "topic": "99999"},  # unknown topic
                {"id": item_ids[2], "topic": topic_ids[0]},
                {"id": item_ids[2], "topic": topic_ids[1]},  # duplicate
                # item_ids[3] missing
            ]
        }

    fake = FakeLLM(
        topics=[_five_top_topics()],
        assignments=[partial_invalid],  # second call uses default_assign
    )
    stats = build_tree(store, fake, leaf_cap=20, max_depth=2)

    assert len(fake.assign_prompts) == 2  # semantic invalidity retried
    assert stats.topics == 4  # four units land on four of the five topics
    assert stats.unresolved == 0
    assert store.overview()["unplaced"] == 0
    assert store.check() == []


def test_build_tree_assignment_second_invalid_accepts_valid_subset(
    tmp_path, store
):
    path = make_simple_journal(
        tmp_path / "journal.jsonl", 4, unique_headings=True
    )
    import_journal(store, path)
    uids = [record["uid"] for record in store.iter_records()]

    def partial(user: str) -> dict:
        topic_ids = parse_id_list(user, "Все id тем:")
        return {
            "assignments": [
                {"id": "U000001", "topic": topic_ids[1]},
                {"id": "U000002", "topic": "99999"},  # unknown topic
                {"id": "U000003", "topic": topic_ids[1]},
                {"id": "U000003", "topic": topic_ids[0]},  # first wins
                # U000004 missing
            ]
        }

    fake = FakeLLM(
        topics=[_five_top_topics()],
        assignments=[partial, partial],
    )
    stats = build_tree(store, fake, leaf_cap=20, max_depth=2)

    assert len(fake.assign_prompts) == 2
    assert stats.unresolved == 2
    root = store.top_nodes()[0]
    first, second = store.children(root["node_id"])[:2]
    assert store.record_node(uids[0])["node_id"] == second["node_id"]
    assert store.record_node(uids[1])["node_id"] == first["node_id"]
    assert store.record_node(uids[2])["node_id"] == second["node_id"]
    assert store.record_node(uids[3])["node_id"] == first["node_id"]
    assert store.overview()["unplaced"] == 0
    assert store.check() == []


# --------------------------------------------------------------------------- #
# LLMUnavailable is never swallowed
# --------------------------------------------------------------------------- #


def test_llm_unavailable_in_topics_propagates(tmp_path, store):
    path = make_simple_journal(tmp_path / "journal.jsonl", 2)
    import_journal(store, path)
    fake = FakeLLM(topics=[LLMUnavailable("server is down")])
    with pytest.raises(LLMUnavailable):
        build_tree(store, fake)
    assert len(fake.topic_prompts) == 1


def test_llm_unavailable_in_assignment_propagates(tmp_path, store):
    path = make_simple_journal(tmp_path / "journal.jsonl", 2)
    import_journal(store, path)
    fake = FakeLLM(assignments=[LLMUnavailable("server is down")])
    with pytest.raises(LLMUnavailable):
        build_tree(store, fake)
    assert len(fake.assign_prompts) == 1
    assert fake.topic_prompts  # topics succeeded before assignment


def test_llm_unavailable_in_split_propagates(tmp_path):
    store, _root_id, topic_id, _uids = _prepared_parent(tmp_path, 10)
    try:
        fake = FakeLLM(topics=[LLMUnavailable("server is down")])
        with pytest.raises(LLMUnavailable):
            split_oversized(store, fake, topic_id, leaf_cap=5, max_depth=4)
        assert len(fake.topic_prompts) == 1
        assert len(store.node_records(topic_id)) == 10
        assert store.children(topic_id) == []
        assert store.check() == []
    finally:
        store.close()


def test_llm_unavailable_in_refresh_propagates(store):
    node_id = store.create_node(
        parent_id=None, title="Черновик", dirty=True
    )
    fake = FakeLLM(summaries=[LLMUnavailable("server is down")])
    with pytest.raises(LLMUnavailable):
        refresh_dirty(store, fake)
    assert len(fake.summary_prompts) == 1
    node = store.get_node(node_id)
    assert node["dirty"] == 1
    assert node["summary"] == ""


# --------------------------------------------------------------------------- #
# refresh_dirty
# --------------------------------------------------------------------------- #


def test_refresh_dirty_success_template_and_dirty_cleared(store):
    root_id = store.create_node(parent_id=None, title="Корень", dirty=False)
    node_a = store.create_node(
        parent_id=root_id, title="Узел А", dirty=True
    )
    node_b = store.create_node(
        parent_id=root_id, title="Узел Б", dirty=True
    )
    store.create_node(
        parent_id=node_b, title="Подраздел про энергию", dirty=False
    )

    uid = "uid-photosynthesis"
    store.insert_record_if_new(
        uid, "факт", "Запись про фотосинтез", "Текст про фотосинтез"
    )
    store.attach_records(node_a, [uid])

    fake = FakeLLM(
        summaries=[
            {
                "summary": "Сгенерированная сводка",
                "keywords": ["новый", "ключ", "поиск"],
            },
            LLMError("temporary failure"),
        ]
    )
    processed = refresh_dirty(store, fake)
    assert processed == 2

    a = store.get_node(node_a)
    assert a["summary"] == "Сгенерированная сводка"
    assert a["keywords"] == ["новый", "ключ", "поиск"]
    assert a["dirty"] == 0

    b = store.get_node(node_b)
    assert b["dirty"] == 0
    assert "Подраздел про энергию" in b["summary"]
    assert "Узел Б" in b["summary"]
    assert b["keywords"]  # template keywords are non-empty

    # The prompt for node_a mentions the record summary; for node_b its child.
    assert len(fake.summary_prompts) == 2
    assert "Запись про фотосинтез" in fake.summary_prompts[0]
    assert "Подраздел про энергию" in fake.summary_prompts[1]
    assert store.check() == []


def test_refresh_dirty_limit(store):
    ids = [
        store.create_node(parent_id=None, title="Корень", dirty=False)
    ]
    for index in range(1, 4):
        ids.append(
            store.create_node(
                parent_id=ids[0], title=f"Узел {index}", dirty=True
            )
        )
    fake = FakeLLM()
    assert refresh_dirty(store, fake, limit=2) == 2
    assert store.get_node(ids[1])["dirty"] == 0
    assert store.get_node(ids[2])["dirty"] == 0
    assert store.get_node(ids[3])["dirty"] == 1
    assert refresh_dirty(store, fake, limit=0) == 0
    assert store.get_node(ids[3])["dirty"] == 1
    assert refresh_dirty(store, fake) == 1
    assert store.get_node(ids[3])["dirty"] == 0


def test_refresh_dirty_template_on_semantically_invalid_summary(store):
    node_id = store.create_node(
        parent_id=None, title="Раздел", dirty=True
    )
    fake = FakeLLM(summaries=[{"summary": "", "keywords": "not-a-list"}])
    assert refresh_dirty(store, fake) == 1
    node = store.get_node(node_id)
    assert node["dirty"] == 0
    assert node["summary"]
    assert isinstance(node["keywords"], list)


# --------------------------------------------------------------------------- #
# build_database
# --------------------------------------------------------------------------- #


def test_build_database_creates_imports_and_meta(tmp_path):
    j1 = write_journal(
        tmp_path / "j1.jsonl",
        [
            record_line(
                1,
                text="Общий текст для дедупликации",
                label="факт",
                summary="Первая запись",
                heading="Глава 1",
            ),
            record_line(2, label="закон", heading="Глава 1"),
            record_line(3, label="умение", heading="Глава 1"),
        ],
    )
    j2 = write_journal(
        tmp_path / "j2.jsonl",
        [
            record_line(
                1,
                text="Общий текст для дедупликации",
                label="факт",
                summary="Другая сводка",
                heading="Глава 2",
            ),
            record_line(
                2,
                text="Второй журнал кварцевыйкристалл",
                label="закон",
                summary="Новая запись 2",
                heading="Глава 2",
            ),
            record_line(
                3,
                text="Третья запись второго журнала",
                label="умение",
                summary="Новая запись 3",
                heading="Глава 2",
            ),
        ],
    )
    db_path = tmp_path / "kb.sqlite"
    fake = FakeLLM()
    progress_messages: list[str] = []

    result = build_database(
        db_path,
        [j1, j2, j1],
        fake,
        leaf_cap=10,
        max_depth=3,
        batch_size=2,
        progress=progress_messages.append,
    )

    assert isinstance(result, BuildResult)
    assert len(result.imports) == 3
    assert all(isinstance(item, ImportResult) for item in result.imports)
    first, second, third = result.imports
    assert (first.skipped, first.records_total, first.records_new, first.records_dup) == (
        False,
        3,
        3,
        0,
    )
    assert (second.skipped, second.records_total, second.records_new, second.records_dup) == (
        False,
        3,
        2,
        1,
    )
    assert third.skipped is True
    assert third.journal_id == first.journal_id
    assert (third.records_total, third.records_new, third.records_dup) == (
        3,
        3,
        0,
    )

    assert result.tree.records == 5
    assert result.tree.unresolved == 0
    assert result.tree.nodes_created == 3  # root + 2 non-empty topics, 5 <= leaf_cap
    assert progress_messages

    assert db_path.exists()
    with Store.open(db_path) as opened:
        overview = opened.overview()
        assert overview["records"] == 5
        assert overview["occurrences"] == 6
        assert overview["journals"] == 2
        assert overview["unplaced"] == 0
        assert overview["nodes"] == result.tree.nodes_created
        assert overview["labels"] == {"факт": 1, "закон": 2, "умение": 2}
        assert overview["root_id"] == opened.top_nodes()[0]["node_id"]
        assert opened.top_nodes()[0]["title"] == "Корпус"
        assert opened.check() == []

        assert opened.get_meta("schema_version") == "1"
        assert opened.get_meta("kb_prompt_version") == "2"
        assert opened.get_meta("leaf_cap") == "10"
        assert opened.get_meta("max_depth") == "3"
        assert opened.get_meta("llm_model") == "fake"
        created_at = opened.get_meta("created_at") or ""
        assert created_at.endswith("Z")
        datetime.fromisoformat(created_at[:-1] + "+00:00")

        cache_count = opened.conn.execute(
            "SELECT COUNT(*) FROM llm_cache"
        ).fetchone()[0]
        assert cache_count > 0

        found = opened.find_records("кварцевыйкристалл")
        assert found and found[0]["uid"] == record_uid(
            "Второй журнал кварцевыйкристалл", "закон"
        )
        assert opened.find_nodes("наука")


def test_build_database_existing_file_refused_and_overwrite(tmp_path):
    j1 = write_journal(tmp_path / "j1.jsonl", [record_line(1)])
    j2 = write_journal(
        tmp_path / "j2.jsonl",
        [record_line(1, text="Другой текст первый"), record_line(2, text="Другой текст второй")],
    )
    db_path = tmp_path / "kb.sqlite"

    result = build_database(db_path, [j1], FakeLLM(), leaf_cap=10, max_depth=3)
    assert result.tree.records == 1

    # Existing file without overwrite -> StoreError, original intact.
    with pytest.raises(StoreError):
        build_database(db_path, [j2], FakeLLM(), leaf_cap=10, max_depth=3)
    with Store.open(db_path) as opened:
        assert opened.overview()["records"] == 1
        assert opened.check() == []

    # Stray -wal/-shm files are removed on overwrite.
    Path(str(db_path) + "-wal").write_bytes(b"garbage-wal")
    Path(str(db_path) + "-shm").write_bytes(b"garbage-shm")

    rebuilt = build_database(
        db_path,
        [j2],
        FakeLLM(),
        overwrite=True,
        leaf_cap=10,
        max_depth=3,
    )
    assert rebuilt.tree.records == 2
    with Store.open(db_path) as opened:
        assert opened.overview()["records"] == 2
        assert opened.overview()["journals"] == 1
        assert [r["text"] for r in opened.iter_records()] == [
            "Другой текст первый",
            "Другой текст второй",
        ]
        assert opened.check() == []


@pytest.mark.parametrize("mode", ["empty_file", "no_journals"])
def test_build_database_empty_records_removes_file(tmp_path, mode):
    db_path = tmp_path / f"kb-{mode}.sqlite"
    paths: list[Path] = []
    if mode == "empty_file":
        empty = tmp_path / "empty.jsonl"
        empty.write_text("\n   \n", encoding="utf-8")
        paths = [empty]

    fake = FakeLLM()
    with pytest.raises(StoreError):
        build_database(db_path, paths, fake)
    assert fake.calls == 0
    assert not db_path.exists()
    assert not Path(str(db_path) + "-wal").exists()
    assert not Path(str(db_path) + "-shm").exists()


def test_build_database_error_cleans_tmp_and_leaves_no_target(tmp_path):
    journal = write_journal(tmp_path / "j.jsonl", [record_line(1)])
    db_path = tmp_path / "kb.sqlite"
    fake = FakeLLM(topics=[LLMUnavailable("server is down")])

    with pytest.raises(LLMUnavailable):
        build_database(db_path, [journal], fake)

    # The failed build is cleaned up completely: no target, no tmp and no
    # WAL/SHM leftovers, and the store was closed (otherwise unlink on
    # Windows would have failed).
    assert not db_path.exists()
    assert not Path(str(db_path) + "-wal").exists()
    assert not Path(str(db_path) + "-shm").exists()
    leftovers = [
        p.name
        for p in tmp_path.iterdir()
        if p.name != "j.jsonl"
    ]
    assert leftovers == []


def test_build_database_error_mid_build_preserves_existing_target(tmp_path):
    j1 = write_journal(tmp_path / "j1.jsonl", [record_line(1)])
    j2 = write_journal(tmp_path / "j2.jsonl", [record_line(2)])
    db_path = tmp_path / "kb.sqlite"
    build_database(db_path, [j1], FakeLLM(), leaf_cap=10, max_depth=3)
    old_bytes = db_path.read_bytes()
    fake = FakeLLM(topics=[LLMUnavailable("server is down")])

    with pytest.raises(LLMUnavailable):
        build_database(
            db_path, [j2], fake, overwrite=True, leaf_cap=10, max_depth=3
        )

    assert db_path.read_bytes() == old_bytes
    with Store.open(db_path) as opened:
        assert opened.overview()["records"] == 1
        assert opened.check() == []
    assert not [
        p for p in tmp_path.iterdir()
        if p.name.endswith(".tmp") or ".tmp-" in p.name
    ]


def test_build_database_overwrite_missing_journal_preserves_old_db(tmp_path):
    j1 = write_journal(tmp_path / "j1.jsonl", [record_line(1)])
    db_path = tmp_path / "kb.sqlite"
    build_database(db_path, [j1], FakeLLM(), leaf_cap=10, max_depth=3)
    old_bytes = db_path.read_bytes()
    missing = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError) as exc_info:
        build_database(
            db_path, [missing], FakeLLM(), overwrite=True,
            leaf_cap=10, max_depth=3,
        )

    assert str(missing) in str(exc_info.value)
    assert db_path.read_bytes() == old_bytes
    with Store.open(db_path) as opened:
        assert opened.overview()["records"] == 1
        assert opened.check() == []
    assert not [
        p for p in tmp_path.iterdir()
        if p.name.endswith(".tmp") or ".tmp-" in p.name
        or p.name.startswith(".")
    ]


def test_build_database_idempotent_rebuild_with_overwrite(tmp_path):
    journal = make_simple_journal(
        tmp_path / "journal.jsonl", 12, unique_headings=True
    )
    db_path = tmp_path / "kb.sqlite"
    fake = FakeLLM()

    first = build_database(
        db_path, [journal], fake, leaf_cap=2, max_depth=3, batch_size=4
    )
    with Store.open(db_path) as opened:
        overview_first = opened.overview()
        assert opened.check() == []
    assert 2 <= overview_first["max_depth"] <= 3

    second = build_database(
        db_path,
        [journal],
        fake,
        overwrite=True,
        leaf_cap=2,
        max_depth=3,
        batch_size=4,
    )
    with Store.open(db_path) as opened:
        overview_second = opened.overview()
        assert opened.check() == []

    assert overview_second == overview_first
    assert second.tree == first.tree
    assert first.tree.splits >= 1
    assert first.tree.unresolved == 0


def test_build_database_uses_cached_llm(tmp_path):
    journal = make_simple_journal(
        tmp_path / "journal.jsonl", 6, unique_headings=True
    )
    db_path = tmp_path / "kb.sqlite"
    fake = FakeLLM()

    build_database(db_path, [journal], fake, leaf_cap=5, max_depth=3)
    first_calls = fake.calls
    assert first_calls == 3  # topics + assign + root summary

    with Store.open(db_path) as store:
        assert store.get_meta("llm_model") == "fake"
        root = store.top_nodes()[0]
        store.delete_node(root["node_id"])
        assert store.top_nodes() == []
        assert len(store.unplaced_records()) == 6
        # Reset AUTOINCREMENT so the rebuilt tree reuses node ids 1..6 and
        # therefore produces exactly the same prompts (same cache keys).
        store.conn.execute("DELETE FROM sqlite_sequence WHERE name = 'nodes'")

        cached = CachedLLM(fake, store.cache_get, store.cache_put)
        stats = build_tree(
            store, cached, leaf_cap=5, max_depth=3, batch_size=60
        )
        assert stats.records == 6
        assert fake.calls == first_calls  # every response came from cache
        assert cached.cache_hits == first_calls
        assert store.check() == []
        assert store.overview()["unplaced"] == 0
