"""Offline tests for ``source.kb.merge`` (no network, scripted FakeLLM)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import pytest

from source.kb.build import build_database
from source.kb.importer import file_sha256, import_journal
from source.kb.llm import LLMError, LLMUnavailable
from source.kb.merge import (
    AddStats,
    MergeStats,
    add_journal,
    merge_databases,
    merge_store_into,
)
from source.kb.prompts import (
    ASSIGN_SCHEMA,
    KB_PROMPT_VERSION,
    MATCH_SCHEMA,
    SUMMARY_SCHEMA,
    TOPICS_SCHEMA,
)
from source.kb.schema import record_uid
from source.kb.store import Store, StoreError


# --------------------------------------------------------------------------- #
# FakeLLM
# --------------------------------------------------------------------------- #


def parse_id_list(user: str, label: str) -> list[str]:
    for line in user.splitlines():
        stripped = line.strip()
        if stripped.startswith(label):
            rest = stripped[len(label):].strip().rstrip(".")
            if not rest or rest.startswith("("):
                return []
            return [part.strip() for part in rest.split(",") if part.strip()]
    return []


def parse_pairs(user: str) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in user.splitlines():
        stripped = line.strip()
        match = re.match(r"^Пара (P\d+):$", stripped)
        if match:
            if current is not None:
                pairs.append(current)
            current = {"pair": match.group(1)}
            continue
        if current is None:
            continue
        if stripped.startswith("A: "):
            current["a"] = stripped[3:].strip()
        elif stripped.startswith("B: "):
            current["b"] = stripped[3:].strip()
    if current is not None:
        pairs.append(current)
    return pairs


class FakeLLM:
    """Scriptable offline LLM double matching the ``chat_json`` protocol."""

    def __init__(
        self,
        *,
        model: str = "fake",
        topics: list[Any] | None = None,
        assignments: list[Any] | None = None,
        summaries: list[Any] | None = None,
        match: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.model = model
        self.calls = 0
        self.topics_queue = list(topics or [])
        self.assign_queue = list(assignments or [])
        self.summary_queue = list(summaries or [])
        self.match_func = match or (lambda _a, _b: False)
        self.topic_prompts: list[str] = []
        self.assign_prompts: list[str] = []
        self.summary_prompts: list[str] = []
        self.match_prompts: list[str] = []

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
        if "Подтемы внутри раздела" in user:
            return {
                "topics": [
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
            }
        return {
            "topics": [
                {
                    "title": f"Тема {index}",
                    "summary": f"Сводка темы {index}",
                    "keywords": [f"ключ{index}", "наука", "знание"],
                }
                for index in range(1, 6)
            ]
        }

    @staticmethod
    def default_assign(user: str) -> dict:
        topic_ids = parse_id_list(user, "Все id тем:")
        item_ids = parse_id_list(user, "Все id элементов:")
        if not topic_ids:
            return {"assignments": []}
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
        if schema is TOPICS_SCHEMA:
            self.topic_prompts.append(user)
            return self._next(self.topics_queue, self.default_topics, user)
        if schema is ASSIGN_SCHEMA:
            self.assign_prompts.append(user)
            return self._next(self.assign_queue, self.default_assign, user)
        if schema is SUMMARY_SCHEMA:
            self.summary_prompts.append(user)
            return self._next(self.summary_queue, self.default_summary, user)
        if schema is MATCH_SCHEMA:
            self.match_prompts.append(user)
            decisions = []
            for pair in parse_pairs(user):
                same = self.match_func(pair.get("a", ""), pair.get("b", ""))
                decisions.append({"pair": pair["pair"], "same": bool(same)})
            return {"decisions": decisions}
        raise AssertionError(f"unexpected schema passed to FakeLLM: {schema!r}")


# --------------------------------------------------------------------------- #
# Journal / store helpers
# --------------------------------------------------------------------------- #


def uid(text: str, label: str = "факт") -> str:
    return record_uid(text, label)


def write_journal_file(
    path: Path, records: list[tuple[str, str, str, str]]
) -> Path:
    """Write ``(source_id, label, summary, text)`` tuples as a JSONL journal."""

    lines = []
    for source_id, label, summary, text in records:
        lines.append(
            json.dumps(
                {
                    "id": source_id,
                    "label": label,
                    "summary": summary,
                    "text": text,
                    "position": {
                        "doc": "book.pdf",
                        "heading_path": ["Раздел"],
                    },
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def create_tree_db(
    db_path: Path,
    journal_path: Path,
    records: list[tuple[str, str, str, str]],
    tree: dict[str, Any],
) -> Path:
    """Create a database from a journal and a manual tree specification."""

    write_journal_file(journal_path, records)
    store = Store.create(
        db_path,
        meta={
            "kb_prompt_version": "1",
            "leaf_cap": "20",
            "max_depth": "4",
        },
    )
    try:
        import_journal(store, journal_path)

        def create(spec: dict[str, Any], parent_id: int | None) -> int:
            node_id = store.create_node(
                parent_id=parent_id,
                title=spec["title"],
                summary=spec.get("summary", ""),
                keywords=spec.get("keywords", ()),
                dirty=bool(spec.get("dirty", False)),
            )
            uids = spec.get("uids", [])
            if uids:
                store.attach_records(node_id, uids)
            for child in spec.get("children", []):
                create(child, node_id)
            return node_id

        create(tree, None)
    finally:
        store.close()
    return db_path


def build_tree_db(
    db_path: Path,
    journal_path: Path,
    records: list[tuple[str, str, str, str]],
    fake: FakeLLM | None = None,
) -> Path:
    write_journal_file(journal_path, records)
    build_database(
        db_path,
        [journal_path],
        fake or FakeLLM(),
        leaf_cap=20,
        max_depth=4,
        batch_size=60,
    )
    return db_path


def tree_snapshot(store: Store) -> tuple[list[tuple], list[tuple]]:
    nodes = [
        tuple(row)
        for row in store.conn.execute(
            "SELECT node_id, parent_id, title, summary, keywords, depth, "
            "path, dirty, created_at FROM nodes ORDER BY node_id"
        ).fetchall()
    ]
    node_records = [
        tuple(row)
        for row in store.conn.execute(
            "SELECT node_id, uid FROM node_records ORDER BY node_id, uid"
        ).fetchall()
    ]
    return nodes, node_records


def child_titles(store: Store, node_id: int) -> list[str]:
    return [child["title"] for child in store.children(node_id)]


# --------------------------------------------------------------------------- #
# 1. Merge disjoint databases
# --------------------------------------------------------------------------- #


def test_merge_disjoint_databases(tmp_path):
    text_a1 = "Альфа текст один про минералы"
    text_a2 = "Альфа текст два про минералы"
    text_b1 = "Бета текст один про планеты"
    text_b2 = "Бета текст два про планеты"
    u_a1, u_a2 = uid(text_a1, "факт"), uid(text_a2, "закон")
    u_b1, u_b2 = uid(text_b1, "умение"), uid(text_b2, "факт")

    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Сводка A1", text_a1),
            ("E000002", "закон", "Сводка A2", text_a2),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Альфа",
                    "keywords": ["альфа", "кварц"],
                    "uids": [u_a1, u_a2],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [
            ("E000001", "умение", "Сводка B1", text_b1),
            ("E000002", "факт", "Сводка B2", text_b2),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Бета",
                    "keywords": ["бета", "гранит"],
                    "uids": [u_b1, u_b2],
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"
    a_bytes = a.read_bytes()
    b_bytes = b.read_bytes()

    stats = merge_databases(a, b, out, FakeLLM())

    assert stats.journals_added == 1
    assert stats.records_added == 2
    assert stats.records_existing == 0
    assert stats.occurrences_added == 2
    assert stats.nodes_matched == 1  # roots matched
    assert stats.nodes_added == 1  # B's child copied
    assert stats.records_merged == 2
    assert stats.splits == 0
    assert stats.refreshed == 0

    with Store.open(out) as store:
        assert store.check() == []
        overview = store.overview()
        assert overview["records"] == 4
        assert overview["occurrences"] == 4
        assert overview["journals"] == 2
        assert overview["nodes"] == 3
        assert overview["unplaced"] == 0
        tops = store.top_nodes()
        assert len(tops) == 1
        assert tops[0]["title"] == "Корпус"
        assert sorted(child_titles(store, tops[0]["node_id"])) == [
            "Альфа",
            "Бета",
        ]
        for record_uid_value in (u_a1, u_a2, u_b1, u_b2):
            assert store.record_node(record_uid_value) is not None

    # Inputs are never modified.
    assert a.read_bytes() == a_bytes
    assert b.read_bytes() == b_bytes


# --------------------------------------------------------------------------- #
# 2. Merge A with A is idempotent
# --------------------------------------------------------------------------- #


def test_merge_same_database_idempotent(tmp_path):
    text1 = "Первая запись для самослияния"
    text2 = "Вторая запись для самослияния"
    u1, u2 = uid(text1, "факт"), uid(text2, "закон")
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Сводка 1", text1),
            ("E000002", "закон", "Сводка 2", text2),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел первый",
                    "keywords": ["первый", "кварц"],
                    "uids": [u1],
                },
                {
                    "title": "Раздел второй",
                    "keywords": ["второй", "гранит"],
                    "uids": [u2],
                },
            ],
        },
    )
    out = tmp_path / "out.sqlite"
    a_bytes = a.read_bytes()

    stats = merge_databases(a, a, out, FakeLLM())

    assert stats.journals_added == 0
    assert stats.records_added == 0
    assert stats.records_existing == 2
    assert stats.occurrences_added == 0
    assert stats.nodes_matched == 3  # root + two children
    assert stats.nodes_added == 0
    assert stats.records_merged == 0

    with Store.open(out) as store:
        assert store.check() == []
        overview = store.overview()
        assert overview["records"] == 2
        assert overview["occurrences"] == 2
        assert overview["journals"] == 1
        assert overview["nodes"] == 3
        assert overview["unplaced"] == 0
        # No duplicate journals/occurrences.
        journals = store.conn.execute(
            "SELECT COUNT(*) FROM journals"
        ).fetchone()[0]
        assert journals == 1
        assert len(store.occurrences(u1)) == 1
        assert len(store.occurrences(u2)) == 1
    assert a.read_bytes() == a_bytes


# --------------------------------------------------------------------------- #
# 3. Overlapping records in different nodes
# --------------------------------------------------------------------------- #


def test_merge_overlapping_records_single_placement(tmp_path):
    shared_text = "Общий текст, встречающийся в обеих базах"
    only_a_text = "Текст только из базы A"
    only_b_text = "Текст только из базы B"
    u_shared = uid(shared_text)
    u_a = uid(only_a_text, "закон")
    u_b = uid(only_b_text, "умение")

    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Общая сводка", shared_text),
            ("E000002", "закон", "Сводка A", only_a_text),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел A",
                    "keywords": ["альфа", "кварц"],
                    "uids": [u_shared, u_a],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [
            ("E000001", "факт", "Общая сводка", shared_text),
            ("E000002", "умение", "Сводка B", only_b_text),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел B",
                    "keywords": ["бета", "гранит"],
                    "uids": [u_shared, u_b],
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"

    stats = merge_databases(a, b, out, FakeLLM())

    assert stats.journals_added == 1
    assert stats.records_added == 1
    assert stats.records_existing == 1
    assert stats.occurrences_added == 2
    assert stats.nodes_matched == 1
    assert stats.nodes_added == 1
    # Shared record already placed in target: only the new B record is merged.
    assert stats.records_merged == 1

    with Store.open(out) as store:
        assert store.check() == []
        assert store.overview()["records"] == 3
        assert store.overview()["occurrences"] == 4
        # Shared record has occurrences from both journals.
        shared_occ = store.occurrences(u_shared)
        assert len(shared_occ) == 2
        assert {occ["journal_id"] for occ in shared_occ} == {1, 2}
        # Single placement: stays in A's node, not moved to B's node.
        placed = store.record_node(u_shared)
        assert placed is not None
        assert placed["title"] == "Раздел A"
        placements = store.conn.execute(
            "SELECT COUNT(*) FROM node_records WHERE uid = ?", (u_shared,)
        ).fetchone()[0]
        assert placements == 1
        assert store.record_node(u_a)["title"] == "Раздел A"
        assert store.record_node(u_b)["title"] == "Раздел B"


# --------------------------------------------------------------------------- #
# 4. Node matching
# --------------------------------------------------------------------------- #


def test_merge_exact_normalized_title_match_no_llm(tmp_path):
    text_a = "Запись из первого дерева"
    text_b = "Запись из второго дерева"
    u_a, u_b = uid(text_a), uid(text_b)
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "§ 3. Механика",
                    "summary": "Механика движения",
                    "keywords": ["физика", "движение"],
                    "uids": [u_a],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Механика",
                    "summary": "Механика движения",
                    "keywords": ["физика", "движение"],
                    "uids": [u_b],
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"
    fake = FakeLLM()

    stats = merge_databases(a, b, out, fake)

    assert fake.match_prompts == []
    assert stats.nodes_matched == 2  # root + child
    assert stats.nodes_added == 0
    assert stats.records_merged == 1
    with Store.open(out) as store:
        assert store.check() == []
        assert store.overview()["nodes"] == 2
        top = store.top_nodes()[0]
        children = store.children(top["node_id"])
        assert len(children) == 1
        attached_uids = {r["uid"] for r in store.node_records(children[0]["node_id"])}
        assert attached_uids == {u_a, u_b}


def test_merge_ambiguous_pair_llm_same_true_and_false(tmp_path):
    text_a = "Запись механики тел"
    text_b = "Запись механики"
    u_a, u_b = uid(text_a), uid(text_b)

    def make_pair(prefix: str) -> tuple[Path, Path]:
        a = create_tree_db(
            tmp_path / f"{prefix}_a.sqlite",
            tmp_path / f"{prefix}_a.jsonl",
            [("E000001", "факт", "Сводка A", text_a)],
            {
                "title": "Корпус",
                "children": [
                    {
                        "title": "Механика тел",
                        "keywords": ["физика", "движение"],
                        "uids": [u_a],
                    }
                ],
            },
        )
        b = create_tree_db(
            tmp_path / f"{prefix}_b.sqlite",
            tmp_path / f"{prefix}_b.jsonl",
            [("E000001", "факт", "Сводка B", text_b)],
            {
                "title": "Корпус",
                "children": [
                    {
                        "title": "Механика",
                        "keywords": ["физика", "движение"],
                        "uids": [u_b],
                    }
                ],
            },
        )
        return a, b

    a, b = make_pair("same")
    out_same = tmp_path / "same_out.sqlite"
    fake_same = FakeLLM(match=lambda _a_title, _b_title: True)
    stats_same = merge_databases(a, b, out_same, fake_same)
    assert len(fake_same.match_prompts) == 1
    assert stats_same.nodes_matched == 2
    assert stats_same.nodes_added == 0
    assert stats_same.records_merged == 1
    with Store.open(out_same) as store:
        assert store.check() == []
        assert store.overview()["nodes"] == 2
        top = store.top_nodes()[0]
        children = store.children(top["node_id"])
        assert len(children) == 1
        attached = {r["uid"] for r in store.node_records(children[0]["node_id"])}
        assert attached == {u_a, u_b}

    a2, b2 = make_pair("diff")
    out_diff = tmp_path / "diff_out.sqlite"
    fake_diff = FakeLLM(match=lambda _a_title, _b_title: False)
    stats_diff = merge_databases(a2, b2, out_diff, fake_diff)
    assert len(fake_diff.match_prompts) == 1
    assert stats_diff.nodes_matched == 1  # only the root
    assert stats_diff.nodes_added == 1  # source child copied as sibling
    assert stats_diff.records_merged == 1
    with Store.open(out_diff) as store:
        assert store.check() == []
        assert store.overview()["nodes"] == 3
        top = store.top_nodes()[0]
        assert sorted(child_titles(store, top["node_id"])) == [
            "Механика",
            "Механика тел",
        ]


def test_merge_llm_unavailable_propagates_and_rolls_back_tree(tmp_path):
    text_a = "Запись раздела из A"
    text_b = "Новая запись раздела из B"
    text_a2 = "Запись механики тел из A"
    u_a, u_b, u_a2 = uid(text_a), uid(text_b), uid(text_a2, "закон")
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Сводка A", text_a),
            ("E000002", "закон", "Сводка A2", text_a2),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел",
                    "keywords": ["общий", "раздел"],
                    "uids": [u_a],
                    "children": [
                        {
                            "title": "Механика тел",
                            "keywords": ["физика", "движение"],
                            "uids": [u_a2],
                        }
                    ],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел",
                    "keywords": ["общий", "раздел"],
                    "uids": [u_b],
                    "children": [
                        {
                            "title": "Механика",
                            "keywords": ["физика", "движение"],
                        }
                    ],
                }
            ],
        },
    )

    def boom(_a_title: str, _b_title: str):
        raise LLMUnavailable("server down")

    with Store.open(a) as target, Store.open(b, readonly=True) as source:
        before = tree_snapshot(target)
        with pytest.raises(LLMUnavailable):
            merge_store_into(target, source, FakeLLM(match=boom))

        after = tree_snapshot(target)
        assert after == before
        # Data merge was committed before tree work, but tree placement was
        # rolled back: the source record is unplaced in target.
        assert target.record(u_b) is not None
        assert target.record_node(u_b) is None
        assert target.check() == []


def test_merge_llm_error_falls_back_to_exact_title_only(tmp_path):
    text_a = "Запись механики тел"
    text_b = "Запись механики"
    u_a, u_b = uid(text_a), uid(text_b)
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Механика тел",
                    "keywords": ["физика", "движение"],
                    "uids": [u_a],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Механика",
                    "keywords": ["физика", "движение"],
                    "uids": [u_b],
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"

    def fail(_a_title: str, _b_title: str):
        raise LLMError("model error")

    fake = FakeLLM(match=fail)
    stats = merge_databases(a, b, out, fake)

    assert len(fake.match_prompts) == 1
    assert stats.nodes_matched == 1  # only root exact match survived
    assert stats.nodes_added == 1
    with Store.open(out) as store:
        assert store.check() == []
        top = store.top_nodes()[0]
        assert sorted(child_titles(store, top["node_id"])) == [
            "Механика",
            "Механика тел",
        ]


# --------------------------------------------------------------------------- #
# 5. Merge triggers split_oversized and dirty refresh
# --------------------------------------------------------------------------- #


def test_merge_splits_oversized_matched_node_and_refreshes_dirty(tmp_path):
    texts_a = ("Запись A один про атомы", "Запись A два про атомы")
    texts_b = ("Запись B один про атомы", "Запись B два про атомы")
    uids_a = [uid(texts_a[0], "факт"), uid(texts_a[1], "закон")]
    uids_b = [uid(texts_b[0], "умение"), uid(texts_b[1], "факт")]
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Сводка A1", texts_a[0]),
            ("E000002", "закон", "Сводка A2", texts_a[1]),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Тема",
                    "summary": "Старая сводка",
                    "keywords": ["тема", "атомы"],
                    "dirty": True,
                    "uids": uids_a,
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [
            ("E000001", "умение", "Сводка B1", texts_b[0]),
            ("E000002", "факт", "Сводка B2", texts_b[1]),
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Тема",
                    "keywords": ["тема", "атомы"],
                    "uids": uids_b,
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"
    split_topics = {
        "topics": [
            {
                "title": "Подтема Альфа",
                "summary": "Первая половина",
                "keywords": ["альфа", "физика", "атом"],
            },
            {
                "title": "Подтема Бета",
                "summary": "Вторая половина",
                "keywords": ["бета", "химия", "атом"],
            },
        ]
    }
    fake = FakeLLM(
        topics=[split_topics],
        summaries=[
            {
                "summary": "Новая сводка темы",
                "keywords": ["новое", "тема", "слово"],
            }
        ],
    )

    stats = merge_databases(a, b, out, fake, leaf_cap=2, max_depth=4)

    assert stats.nodes_matched == 2  # root + Тема
    assert stats.splits == 1
    assert stats.fallback_splits == 0
    assert stats.refreshed == 1
    assert len(fake.topic_prompts) == 1
    assert "Подтемы внутри раздела «Тема»" in fake.topic_prompts[0]
    assert len(fake.summary_prompts) == 1

    with Store.open(out) as store:
        assert store.check() == []
        top = store.top_nodes()[0]
        topic = store.children(top["node_id"])[0]
        assert topic["title"] == "Тема"
        assert topic["dirty"] == 0
        assert topic["summary"] == "Новая сводка темы"
        assert store.node_records(topic["node_id"]) == []
        subtopics = store.children(topic["node_id"])
        assert sorted(child["title"] for child in subtopics) == [
            "Подтема Альфа",
            "Подтема Бета",
        ]
        placed = []
        for child in subtopics:
            placed.extend(
                record["uid"] for record in store.node_records(child["node_id"])
            )
        assert sorted(placed) == sorted(uids_a + uids_b)
        assert store.overview()["unplaced"] == 0


# --------------------------------------------------------------------------- #
# 6. merge_databases path handling / atomicity / overwrite
# --------------------------------------------------------------------------- #


def test_merge_databases_path_validation_and_atomicity(tmp_path):
    text_a = "Запись A для проверки путей"
    text_b = "Запись B для проверки путей"
    u_a, u_b = uid(text_a), uid(text_b)
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел A",
                    "keywords": ["альфа", "кварц"],
                    "uids": [u_a],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел B",
                    "keywords": ["бета", "гранит"],
                    "uids": [u_b],
                }
            ],
        },
    )

    # out == input is rejected.
    for bad_out in (a, b):
        with pytest.raises(StoreError):
            merge_databases(a, b, bad_out, FakeLLM(), overwrite=True)
        with pytest.raises(StoreError):
            merge_databases(a, b, bad_out, FakeLLM())

    # Existing out without overwrite is rejected and left intact.
    out = tmp_path / "out.sqlite"
    original = b"ORIGINAL_OUT_CONTENT"
    out.write_bytes(original)
    with pytest.raises(StoreError):
        merge_databases(a, b, out, FakeLLM())
    assert out.read_bytes() == original
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    # Overwrite succeeds.
    stats = merge_databases(a, b, out, FakeLLM(), overwrite=True)
    assert stats.records_added == 1
    with Store.open(out) as store:
        assert store.check() == []
        assert store.overview()["records"] == 2
        assert store.overview()["nodes"] == 3
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    # Error during merge leaves the original out intact and removes tmp files.
    out.write_bytes(original)

    # Make matching ambiguous so the failing LLM is actually invoked.
    c = create_tree_db(
        tmp_path / "c.sqlite",
        tmp_path / "c.jsonl",
        [("E000001", "факт", "Сводка C", text_a)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Механика тел",
                    "keywords": ["физика", "движение"],
                    "uids": [u_a],
                }
            ],
        },
    )
    d = create_tree_db(
        tmp_path / "d.sqlite",
        tmp_path / "d.jsonl",
        [("E000001", "факт", "Сводка D", text_b)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Механика",
                    "keywords": ["физика", "движение"],
                    "uids": [u_b],
                }
            ],
        },
    )
    before_files = sorted(p.name for p in tmp_path.iterdir())

    def boom(_a_title: str, _b_title: str):
        raise LLMUnavailable("down")

    with pytest.raises(LLMUnavailable):
        merge_databases(
            c, d, out, FakeLLM(match=boom), overwrite=True
        )
    assert out.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == before_files
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


# --------------------------------------------------------------------------- #
# 7. add_journal
# --------------------------------------------------------------------------- #


def test_add_journal_new_records_and_duplicates_then_noop(tmp_path):
    text_a1 = "Альфа запись один для добавления"
    text_a2 = "Альфа запись два для добавления"
    text_b_new1 = "Бета новая запись один"
    text_b_new2 = "Бета новая запись два"
    u_a1 = uid(text_a1, "факт")
    u_a2 = uid(text_a2, "закон")
    u_new1 = uid(text_b_new1, "умение")
    u_new2 = uid(text_b_new2, "факт")
    db = build_tree_db(
        tmp_path / "db.sqlite",
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Сводка A1", text_a1),
            ("E000002", "закон", "Сводка A2", text_a2),
        ],
    )
    journal_b = write_journal_file(
        tmp_path / "b.jsonl",
        [
            ("E000001", "факт", "Сводка A1", text_a1),  # duplicate of A
            ("E000002", "умение", "Сводка B1", text_b_new1),
            ("E000003", "факт", "Сводка B2", text_b_new2),
        ],
    )

    stats = add_journal(db, journal_b, FakeLLM())

    assert isinstance(stats, AddStats)
    assert stats.imported.skipped is False
    assert stats.imported.records_total == 3
    assert stats.imported.records_new == 2
    assert stats.imported.records_dup == 1
    assert stats.pending == 2
    assert stats.merge is not None
    assert stats.merge.records_merged == 2
    assert stats.merge.nodes_added == 0
    assert stats.merge.nodes_matched == 2  # root + 1 non-empty topic (empty proposals pruned)

    with Store.open(db) as store:
        assert store.check() == []
        overview = store.overview()
        assert overview["records"] == 4
        assert overview["occurrences"] == 5  # A's 2 + B's 3
        assert overview["journals"] == 2
        assert overview["unplaced"] == 0
        assert overview["nodes"] == 2
        assert len(store.occurrences(u_a1)) == 2
        assert store.record_node(u_a1) is not None
        assert store.record_node(u_a2) is not None
        assert store.record_node(u_new1) is not None
        assert store.record_node(u_new2) is not None

        nodes_before, placed_before = tree_snapshot(store)

    # Second add of the same journal is a no-op.
    stats2 = add_journal(db, journal_b, FakeLLM())
    assert stats2.imported.skipped is True
    assert stats2.pending == 0
    assert stats2.merge is None
    with Store.open(db) as store:
        assert store.check() == []
        assert store.overview()["records"] == 4
        assert store.overview()["occurrences"] == 5
        assert store.overview()["nodes"] == 2
        nodes_after, placed_after = tree_snapshot(store)
        assert nodes_after == nodes_before
        assert placed_after == placed_before


def test_add_journal_into_db_without_tree_builds_tree(tmp_path):
    text1 = "Запись без дерева один"
    text2 = "Запись без дерева два"
    journal = write_journal_file(
        tmp_path / "a.jsonl",
        [
            ("E000001", "факт", "Сводка 1", text1),
            ("E000002", "закон", "Сводка 2", text2),
        ],
    )
    db = tmp_path / "notree.sqlite"
    store = Store.create(
        db,
        meta={"kb_prompt_version": "1", "leaf_cap": "20", "max_depth": "4"},
    )
    try:
        import_journal(store, journal)
        assert store.top_nodes() == []
    finally:
        store.close()

    stats = add_journal(db, journal, FakeLLM())

    assert stats.imported.skipped is True
    assert stats.pending == 2
    assert stats.merge is not None
    assert stats.merge.nodes_added == 2  # root + 1 non-empty topic
    assert stats.merge.records_merged == 2
    assert stats.merge.splits == 0
    assert stats.merge.refreshed == 1  # root summary
    with Store.open(db) as store:
        assert store.check() == []
        assert store.overview()["nodes"] == 2
        assert store.overview()["unplaced"] == 0
        assert store.record_node(uid(text1)) is not None
        assert store.record_node(uid(text2, "закон")) is not None


def test_add_journal_broken_journal_does_not_corrupt_tree(tmp_path):
    text1 = "Корректная запись дерева"
    db = build_tree_db(
        tmp_path / "db.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка 1", text1)],
    )
    broken = tmp_path / "broken.jsonl"
    broken.write_text(
        json.dumps(
            {
                "id": "E000001",
                "label": "факт",
                "summary": "Сводка",
                "text": "Ещё одна запись",
            },
            ensure_ascii=False,
        )
        + "\n{not valid json\n",
        encoding="utf-8",
    )
    with Store.open(db) as store:
        before = tree_snapshot(store)
        nodes_count = store.overview()["nodes"]
        records_count = store.overview()["records"]

    with pytest.raises(ValueError) as exc_info:
        add_journal(db, broken, FakeLLM())
    assert "line 2" in str(exc_info.value)

    with Store.open(db) as store:
        after = tree_snapshot(store)
        assert after == before
        assert store.overview()["nodes"] == nodes_count
        assert store.overview()["records"] == records_count
        assert store.check() == []


# --------------------------------------------------------------------------- #
# Extra: merge into an empty target and source without a tree
# --------------------------------------------------------------------------- #


def test_merge_into_target_without_tree_copies_whole_tree(tmp_path):
    text_a = "Запись цели без дерева"
    text_b = "Запись источника с деревом"
    u_a, u_b = uid(text_a), uid(text_b)
    write_journal_file(
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
    )
    write_journal_file(
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
    )
    target = Store.create(
        tmp_path / "target.sqlite",
        meta={"kb_prompt_version": "1", "leaf_cap": "20", "max_depth": "4"},
    )
    try:
        import_journal(target, tmp_path / "a.jsonl")
        source = Store.create(
            tmp_path / "source.sqlite",
            meta={"kb_prompt_version": "1", "leaf_cap": "20", "max_depth": "4"},
        )
        try:
            import_journal(source, tmp_path / "b.jsonl")
            root = source.create_node(
                parent_id=None,
                title="Корпус",
                summary="Корень",
                keywords=["корпус"],
                dirty=False,
            )
            child = source.create_node(
                parent_id=root,
                title="Тема",
                summary="Сводка темы",
                keywords=["тема", "наука"],
                dirty=False,
            )
            source.attach_records(child, [u_b])
            stats = merge_store_into(target, source, FakeLLM())
        finally:
            source.close()
    finally:
        target.close()

    assert stats.nodes_matched == 0
    assert stats.nodes_added == 2  # root + child copied as-is
    assert stats.records_merged == 1
    assert stats.records_added == 1
    assert stats.journals_added == 1
    with Store.open(target.path) as store:
        assert store.check() == []
        assert store.overview()["nodes"] == 2
        assert store.overview()["records"] == 2
        assert store.record_node(u_a) is None  # target record stays unplaced
        placed = store.record_node(u_b)
        assert placed is not None
        assert placed["title"] == "Тема"


def test_merge_source_without_tree_merges_data_only(tmp_path):
    text_a = "Запись с деревом"
    text_b = "Запись без дерева"
    u_a, u_b = uid(text_a), uid(text_b)
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Раздел",
                    "keywords": ["раздел", "наука"],
                    "uids": [u_a],
                }
            ],
        },
    )
    b = tmp_path / "b.sqlite"
    write_journal_file(
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
    )
    store = Store.create(
        b,
        meta={"kb_prompt_version": "1", "leaf_cap": "20", "max_depth": "4"},
    )
    try:
        import_journal(store, tmp_path / "b.jsonl")
    finally:
        store.close()

    out = tmp_path / "out.sqlite"
    stats = merge_databases(a, b, out, FakeLLM(), overwrite=False)

    assert stats.records_added == 1
    assert stats.occurrences_added == 1
    assert stats.nodes_matched == 0
    assert stats.nodes_added == 0
    with Store.open(out) as store:
        assert store.check() == []
        assert store.overview()["records"] == 2
        assert store.overview()["nodes"] == 2
        assert store.overview()["unplaced"] == 1
        assert store.record_node(u_b) is None


# --------------------------------------------------------------------------- #
# Audit fixes: single root, copied-subtree caps, tree-less target, meta
# --------------------------------------------------------------------------- #


def test_merge_into_tree_less_target_splits_copied_oversized_node(tmp_path):
    texts = [f"Запись источника без дерева номер {index}" for index in range(1, 11)]
    records = [
        (f"E{index:06d}", "факт", f"Сводка {index}", texts[index - 1])
        for index in range(1, 11)
    ]
    uids = [uid(text, "факт") for text in texts]
    source_db = create_tree_db(
        tmp_path / "source.sqlite",
        tmp_path / "source.jsonl",
        records,
        {"title": "Корпус", "uids": uids},
    )
    target_db = tmp_path / "target.sqlite"
    Store.create(
        target_db,
        meta={"kb_prompt_version": "1", "leaf_cap": "20", "max_depth": "4"},
    ).close()

    with Store.open(target_db) as target, Store.open(
        source_db, readonly=True
    ) as source:
        stats = merge_store_into(
            target, source, FakeLLM(), leaf_cap=2, max_depth=2, batch_size=4
        )

    assert stats.nodes_added == 1  # copied source top node
    assert stats.splits >= 1
    assert stats.records_merged == 10
    with Store.open(target_db) as store:
        assert store.check() == []
        tops = store.top_nodes()
        assert len(tops) == 1
        root = tops[0]
        assert store.children(root["node_id"])
        assert store.node_records(root["node_id"]) == []
        assert store.overview()["nodes"] > 1
        assert store.overview()["unplaced"] == 0
        placed: set[str] = set()
        for row in store.conn.execute("SELECT node_id FROM nodes").fetchall():
            placed.update(
                record["uid"]
                for record in store.node_records(int(row[0]))
            )
        assert placed == set(uids)


def test_merge_different_root_titles_keeps_single_root_and_merges_children(
    tmp_path,
):
    text_a = "Запись A общего раздела"
    text_b = "Запись B общего раздела"
    text_b2 = "Запись B дополнительного раздела"
    u_a, u_b, u_b2 = uid(text_a), uid(text_b), uid(text_b2)
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {
            "title": "Корпус A",
            "children": [
                {
                    "title": "Общий раздел",
                    "keywords": ["общий", "раздел"],
                    "uids": [u_a],
                }
            ],
        },
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [
            ("E000001", "факт", "Сводка B", text_b),
            ("E000002", "факт", "Сводка B2", text_b2),
        ],
        {
            "title": "Корпус B",
            "children": [
                {
                    "title": "Общий раздел",
                    "keywords": ["общий", "раздел"],
                    "uids": [u_b],
                },
                {
                    "title": "Дополнительный раздел",
                    "keywords": ["дополнительный", "раздел"],
                    "uids": [u_b2],
                },
            ],
        },
    )
    out = tmp_path / "out.sqlite"

    stats = merge_databases(a, b, out, FakeLLM())

    assert stats.nodes_matched == 2  # root pair + shared child
    assert stats.nodes_added == 1
    with Store.open(out) as store:
        assert store.check() == []
        tops = store.top_nodes()
        assert len(tops) == 1
        assert tops[0]["title"] == "Корпус A"
        assert sorted(child_titles(store, tops[0]["node_id"])) == [
            "Дополнительный раздел",
            "Общий раздел",
        ]
        assert store.record_node(u_a)["title"] == "Общий раздел"
        assert store.record_node(u_b)["title"] == "Общий раздел"
        assert store.record_node(u_b2)["title"] == "Дополнительный раздел"


def test_merge_unmatched_source_top_becomes_child_of_target_root(tmp_path):
    text_a = "Запись цели с корнем"
    text_b1 = "Запись источника в корне"
    text_b2 = "Запись источника отдельной темы"
    u_a, u_b1, u_b2 = uid(text_a), uid(text_b1), uid(text_b2)
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {"title": "Корпус", "uids": [u_a]},
    )
    write_journal_file(
        tmp_path / "b.jsonl",
        [
            ("E000001", "факт", "Сводка B1", text_b1),
            ("E000002", "факт", "Сводка B2", text_b2),
        ],
    )
    b = tmp_path / "b.sqlite"
    source = Store.create(
        b,
        meta={"kb_prompt_version": "1", "leaf_cap": "20", "max_depth": "4"},
    )
    try:
        import_journal(source, tmp_path / "b.jsonl")
        src_root = source.create_node(
            parent_id=None, title="Корпус", summary="", keywords=()
        )
        source.attach_records(src_root, [u_b1])
        extra = source.create_node(
            parent_id=None,
            title="Отдельная тема",
            summary="",
            keywords=[],
        )
        source.attach_records(extra, [u_b2])
    finally:
        source.close()

    out = tmp_path / "out.sqlite"
    stats = merge_databases(a, b, out, FakeLLM())

    assert stats.nodes_matched == 1  # source root matched target root
    assert stats.nodes_added == 1
    with Store.open(out) as store:
        assert store.check() == []
        tops = store.top_nodes()
        assert len(tops) == 1
        assert tops[0]["title"] == "Корпус"
        root_children = {
            child["title"]: child
            for child in store.children(tops[0]["node_id"])
        }
        assert set(root_children) == {"Отдельная тема"}
        assert store.record_node(u_b1)["node_id"] == tops[0]["node_id"]
        assert (
            store.record_node(u_b2)["node_id"]
            == root_children["Отдельная тема"]["node_id"]
        )
        assert store.record_node(u_a)["node_id"] == tops[0]["node_id"]


def test_merge_unmatched_copied_child_split_with_smaller_leaf_cap(tmp_path):
    text_a = "Запись цели для копируемого поддерева"
    texts_b = [
        f"Запись источника большого раздела {index}" for index in range(1, 11)
    ]
    uids_b = [uid(text) for text in texts_b]
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {"title": "Корпус", "uids": [uid(text_a)]},
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [
            (f"E{index:06d}", "факт", f"Сводка {index}", texts_b[index - 1])
            for index in range(1, 11)
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Большой раздел",
                    "keywords": ["большой", "раздел"],
                    "uids": uids_b,
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"

    stats = merge_databases(
        a, b, out, FakeLLM(), leaf_cap=2, max_depth=2, batch_size=4
    )

    assert stats.nodes_matched == 1  # roots
    assert stats.nodes_added == 1  # copied child subtree root
    assert stats.splits >= 1
    with Store.open(out) as store:
        assert store.check() == []
        tops = store.top_nodes()
        assert len(tops) == 1
        children = store.children(tops[0]["node_id"])
        assert len(children) == 1
        copied = children[0]
        assert copied["title"] == "Большой раздел"
        assert store.children(copied["node_id"])
        assert store.node_records(copied["node_id"]) == []
        assert store.overview()["unplaced"] == 0


def test_merge_same_database_with_smaller_leaf_cap_splits(tmp_path):
    texts = [f"Запись самослияния с новым капом {index}" for index in range(1, 7)]
    uids = [uid(text) for text in texts]
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [
            (f"E{index:06d}", "факт", f"Сводка {index}", texts[index - 1])
            for index in range(1, 7)
        ],
        {
            "title": "Корпус",
            "children": [
                {
                    "title": "Тема",
                    "keywords": ["тема", "кап"],
                    "uids": uids,
                }
            ],
        },
    )
    out = tmp_path / "out.sqlite"

    stats = merge_databases(
        a, a, out, FakeLLM(), leaf_cap=2, max_depth=2, batch_size=4
    )

    assert stats.splits >= 1
    with Store.open(out) as store:
        assert store.check() == []
        assert store.overview()["unplaced"] == 0
        top = store.top_nodes()[0]
        topic = store.children(top["node_id"])[0]
        assert store.children(topic["node_id"])
        assert store.node_records(topic["node_id"]) == []


def test_merge_overwrite_replace_failure_preserves_old_out(
    tmp_path, monkeypatch
):
    text_a = "Запись A для сбоя замены"
    text_b = "Запись B для сбоя замены"
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {"title": "Корпус", "uids": [uid(text_a)]},
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {"title": "Корпус", "uids": [uid(text_b)]},
    )
    out = tmp_path / "out.sqlite"
    original = b"ORIGINAL_OUT_CONTENT"
    out.write_bytes(original)
    stale_wal = Path(str(out) + "-wal")
    stale_wal.write_bytes(b"stale-wal")
    before_files = sorted(p.name for p in tmp_path.iterdir())

    def boom(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr("source.kb.merge.os.replace", boom)
    with pytest.raises(OSError):
        merge_databases(a, b, out, FakeLLM(), overwrite=True)

    assert out.read_bytes() == original
    assert stale_wal.read_bytes() == b"stale-wal"
    assert sorted(p.name for p in tmp_path.iterdir()) == before_files


def test_merge_databases_copies_uncheckpointed_wal_of_input_a(tmp_path):
    text_a = "Запись A в основной базе"
    text_wal = "Запись A только в WAL"
    text_b = "Запись B во второй базе"
    u_wal = uid(text_wal, "закон")
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {"title": "Корпус", "uids": [uid(text_a)]},
    )
    wal_journal = write_journal_file(
        tmp_path / "wal.jsonl",
        [("E000002", "закон", "Сводка WAL", text_wal)],
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {"title": "Корпус", "uids": [uid(text_b)]},
    )
    out = tmp_path / "out.sqlite"

    # Keep A open so its new journal/record stay committed only in A-wal.
    holder = Store.open(a)
    try:
        import_journal(holder, wal_journal)
        wal_path = Path(str(a) + "-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0
        merge_databases(a, b, out, FakeLLM())
    finally:
        holder.close()

    with Store.open(out) as store:
        assert store.check() == []
        assert store.record(u_wal) is not None
        assert {record["uid"] for record in store.iter_records()} == {
            uid(text_a),
            uid(text_b),
            u_wal,
        }
        assert store.overview()["journals"] == 3


def test_merge_updates_meta_and_keeps_created_at(tmp_path):
    text_a = "Запись A для метаданных слияния"
    text_b = "Запись B для метаданных слияния"
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {"title": "Корпус", "uids": [uid(text_a)]},
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {"title": "Корпус", "uids": [uid(text_b)]},
    )
    with Store.open(a) as store:
        a_created_at = store.get_meta("created_at")
        a_schema = store.get_meta("schema_version")
    out = tmp_path / "out.sqlite"

    merge_databases(
        a,
        b,
        out,
        FakeLLM(model="merged-model"),
        leaf_cap=7,
        max_depth=3,
        batch_size=5,
    )

    with Store.open(out) as store:
        assert store.check() == []
        assert store.get_meta("leaf_cap") == "7"
        assert store.get_meta("max_depth") == "3"
        assert store.get_meta("llm_model") == "merged-model"
        assert store.get_meta("kb_prompt_version") == KB_PROMPT_VERSION
        assert store.get_meta("created_at") == a_created_at
        assert store.get_meta("schema_version") == a_schema


def test_merge_store_into_updates_target_meta(tmp_path):
    text_a = "Запись A прямого слияния"
    text_b = "Запись B прямого слияния"
    a = create_tree_db(
        tmp_path / "a.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
        {"title": "Корпус", "uids": [uid(text_a)]},
    )
    b = create_tree_db(
        tmp_path / "b.sqlite",
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", text_b)],
        {"title": "Корпус", "uids": [uid(text_b)]},
    )

    with Store.open(a) as target, Store.open(b, readonly=True) as source:
        merge_store_into(
            target,
            source,
            FakeLLM(model="direct-model"),
            leaf_cap=5,
            max_depth=2,
        )
        assert target.check() == []
        assert target.get_meta("leaf_cap") == "5"
        assert target.get_meta("max_depth") == "2"
        assert target.get_meta("llm_model") == "direct-model"
        assert target.get_meta("kb_prompt_version") == KB_PROMPT_VERSION


def test_add_journal_updates_meta_even_when_no_pending(tmp_path):
    text_a = "Запись A для метаданных добавления"
    db = build_tree_db(
        tmp_path / "db.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
    )
    journal_b = write_journal_file(
        tmp_path / "b.jsonl",
        [("E000001", "факт", "Сводка B", "Запись B для метаданных")],
    )

    add_journal(
        db,
        journal_b,
        FakeLLM(model="add-model"),
        leaf_cap=9,
        max_depth=5,
        batch_size=7,
    )
    with Store.open(db) as store:
        assert store.check() == []
        assert store.get_meta("leaf_cap") == "9"
        assert store.get_meta("max_depth") == "5"
        assert store.get_meta("llm_model") == "add-model"
        assert store.get_meta("kb_prompt_version") == KB_PROMPT_VERSION

    # Re-adding the same journal is skipped (no pending records) but meta is
    # still refreshed.
    stats = add_journal(
        db, journal_b, FakeLLM(model="skip-model"), leaf_cap=4, max_depth=1
    )
    assert stats.imported.skipped is True
    assert stats.pending == 0
    with Store.open(db) as store:
        assert store.get_meta("leaf_cap") == "4"
        assert store.get_meta("max_depth") == "1"
        assert store.get_meta("llm_model") == "skip-model"
        assert store.get_meta("kb_prompt_version") == KB_PROMPT_VERSION
        assert store.check() == []


def test_add_journal_empty_journal_raises_and_removes_journal_row(tmp_path):
    text_a = "Запись A перед пустым журналом"
    db = build_tree_db(
        tmp_path / "db.sqlite",
        tmp_path / "a.jsonl",
        [("E000001", "факт", "Сводка A", text_a)],
    )
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n   \n", encoding="utf-8")

    with pytest.raises(StoreError) as exc_info:
        add_journal(db, empty, FakeLLM())

    assert "journal has no records" in str(exc_info.value)
    assert str(empty) in str(exc_info.value)
    with Store.open(db) as store:
        assert store.check() == []
        assert store.overview()["journals"] == 1
        count = store.conn.execute(
            "SELECT COUNT(*) FROM journals WHERE sha256 = ?",
            (file_sha256(empty),),
        ).fetchone()[0]
        assert count == 0

    # The row was removed, so retrying imports and raises again rather than
    # being treated as an already imported skipped journal.
    with pytest.raises(StoreError):
        add_journal(db, empty, FakeLLM())
