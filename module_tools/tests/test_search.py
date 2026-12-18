"""Offline tests for the recursive LLM-guided search over the knowledge tree."""

from __future__ import annotations

import pytest

from source.tools.db import KnowledgeDBError
from source.tools.llm import LLMError, LLMUnavailable
from source.tools.prompts import RECORD_SYSTEM_PROMPT, SELECT_SCHEMA, TOPIC_SYSTEM_PROMPT
from source.tools.search import SearchConfig, search_knowledge


class FakeLLM:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    def chat_json(self, *, system: str, user: str, schema: dict, name: str = "result"):
        self.calls.append(
            {"system": system, "user": user, "schema": schema, "name": name}
        )
        if not self._replies:
            raise AssertionError(f"unexpected model call #{len(self.calls)} ({name})")
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _nodes():
    return [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "summary": "Корень", "path": "1"},
        {
            "node_id": 2, "parent_id": 1, "title": "Матрицы",
            "summary": "Операции с матрицами", "keywords": ["матрица", "умножение"],
            "depth": 1, "path": "1/2",
        },
        {
            "node_id": 3, "parent_id": 1, "title": "Логика",
            "summary": "Кванторы и множества", "keywords": ["логика", "квантор"],
            "depth": 1, "path": "1/3",
        },
        {"node_id": 4, "parent_id": 2, "title": "Умножение", "depth": 2, "path": "1/2/4"},
        {"node_id": 5, "parent_id": 2, "title": "Определитель", "depth": 2, "path": "1/2/5"},
        {"node_id": 6, "parent_id": 3, "title": "Кванторы", "depth": 2, "path": "1/3/6"},
        {"node_id": 7, "parent_id": 1, "title": "Прочее", "depth": 1, "path": "1/7"},
    ]


def _records():
    return [
        {"uid": "u1", "label": "факт", "summary": "Правило умножения", "text": "Строка на столбец", "node_id": 4},
        {"uid": "u2", "label": "закон", "summary": "Ассоциативность", "text": "(AB)C = A(BC)", "node_id": 4},
        {"uid": "u3", "label": "закон", "summary": "Определитель", "text": "|AB| = |A||B|", "node_id": 5},
        {"uid": "u4", "label": "умение", "summary": "Квантор", "text": "Для всех x", "node_id": 6},
        {"uid": "u5", "label": "факт", "summary": "Прочее", "text": "Прочая запись", "node_id": 7},
    ]


@pytest.fixture
def kb(make_kb):
    return make_kb(_nodes(), _records())


def _run(kb, replies, query="как умножать матрицы", **config):
    llm = FakeLLM(replies)
    result = search_knowledge(kb, query, llm, config=SearchConfig(**config))
    return result, llm


# --------------------------------------------------------------------------- #
# Recursion
# --------------------------------------------------------------------------- #


def test_recursive_descent_and_record_selection(kb):
    replies = [
        {"selected": ["C1"]},          # root -> [2] Матрицы
        {"selected": ["C1", "C2"]},    # Матрицы -> [4] Умножение, [5] Определитель
        {"selected": ["R1"]},          # leaf 4 -> u1
        {"selected": []},              # leaf 5 -> nothing
    ]
    result, llm = _run(kb, replies)

    assert [hit.uid for hit in result.hits] == ["u1"]
    hit = result.hits[0]
    assert hit.label == "факт"
    assert hit.summary == "Правило умножения"
    assert hit.text == "Строка на столбец"
    assert hit.node_id == 4 and hit.node_title == "Умножение"
    assert hit.path == [
        {"node_id": 1, "title": "Корпус"},
        {"node_id": 2, "title": "Матрицы"},
        {"node_id": 4, "title": "Умножение"},
    ]
    assert result.llm_calls == 4
    assert result.visited_nodes == 4
    assert result.reason == "exhausted"

    assert [call["name"] for call in llm.calls] == [
        "topics", "topics", "records", "records"
    ]
    assert all("как умножать матрицы" in call["user"] for call in llm.calls)
    assert llm.calls[0]["system"] == TOPIC_SYSTEM_PROMPT
    assert llm.calls[2]["system"] == RECORD_SYSTEM_PROMPT
    assert all(call["schema"] is SELECT_SCHEMA for call in llm.calls)
    # local ids, not database ids/uids, are shown to the model
    assert "id: C1" in llm.calls[0]["user"] and "Матрицы" in llm.calls[0]["user"]
    assert "id: C1" in llm.calls[1]["user"] and "Умножение" in llm.calls[1]["user"]
    assert "id: R1" in llm.calls[2]["user"] and "u1" not in llm.calls[2]["user"]
    assert [step["action"] for step in result.trace] == [
        "topics", "topics", "records", "records"
    ]
    assert result.trace[0]["selected"] == [{"node_id": 2, "title": "Матрицы"}]
    assert result.trace[2]["selected"] == ["u1"]


def test_limit_stops_search_early(kb):
    replies = [
        {"selected": ["C1", "C2"]},    # root -> 2, 3
        {"selected": ["C1", "C2"]},    # node 2 -> 4, 5
        {"selected": ["R1", "R2"]},    # node 4 -> u1, u2 (only u1 fits)
    ]
    result, llm = _run(kb, replies, limit=1)

    assert [hit.uid for hit in result.hits] == ["u1"]
    assert result.reason == "limit_reached"
    assert result.llm_calls == 3
    assert len(llm.calls) == 3  # node 5 was never visited


def test_selected_children_are_visited_in_llm_order(kb):
    replies = [
        {"selected": ["C2", "C1"]},    # root -> first 3 (Логика), then 2 (Матрицы)
        {"selected": ["C1"]},          # 3 -> 6 (Кванторы)
        {"selected": ["R1"]},          # 6 -> u4
        {"selected": ["C1"]},          # 2 -> 4 (Умножение)
        {"selected": ["R1", "R2"]},    # 4 -> u1, u2 (only u1 fits, remaining=1)
    ]
    result, llm = _run(kb, replies, limit=2)

    assert [hit.uid for hit in result.hits] == ["u4", "u1"]
    assert result.reason == "limit_reached"
    assert result.llm_calls == 5
    assert result.trace[0]["selected"][0]["title"] == "Логика"


def test_max_children_caps_selected_topics(kb):
    replies = [
        {"selected": ["C1", "C2", "C3"]},  # only C1 fits max_children=1
        {"selected": ["C1", "C2"]},        # node 2: only C1 (node 4)
        {"selected": ["R1"]},              # node 4 -> u1
    ]
    result, llm = _run(kb, replies, max_children=1)
    assert [hit.uid for hit in result.hits] == ["u1"]
    assert result.trace[0]["selected"] == [{"node_id": 2, "title": "Матрицы"}]
    assert result.trace[1]["selected"] == [{"node_id": 4, "title": "Умножение"}]
    assert len(llm.calls) == 3


def test_unknown_and_duplicate_ids_are_ignored(kb):
    replies = [
        {"selected": ["C1", "C1", "C99", "C2"]},  # C1 = node 2, C2 = node 3
        {"selected": []},                         # node 2: nothing
        {"selected": ["C1"]},                     # node 3 -> node 6 (Кванторы)
        {"selected": ["R1"]},                     # node 6 -> u4
    ]
    result, llm = _run(kb, replies)
    assert [hit.uid for hit in result.hits] == ["u4"]
    assert result.trace[0]["selected"] == [
        {"node_id": 2, "title": "Матрицы"},
        {"node_id": 3, "title": "Логика"},
    ]
    assert result.reason == "exhausted"


# --------------------------------------------------------------------------- #
# Mixed nodes, synthetic root, empty things
# --------------------------------------------------------------------------- #


def test_internal_node_records_and_children(make_kb):
    nodes = [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "path": "1"},
        {"node_id": 2, "parent_id": 1, "title": "Родитель", "summary": "С детьми", "depth": 1, "path": "1/2"},
        {"node_id": 3, "parent_id": 2, "title": "Ребёнок", "depth": 2, "path": "1/2/3"},
    ]
    records = [
        {"uid": "r-parent", "label": "факт", "summary": "Запись узла", "text": "Текст 1", "node_id": 2},
        {"uid": "r-child", "label": "закон", "summary": "Запись ребёнка", "text": "Текст 2", "node_id": 3},
    ]
    db = make_kb(nodes, records)
    replies = [
        {"selected": ["C1"]},  # root -> 2
        {"selected": ["R1"]},  # records at node 2
        {"selected": ["C1"]},  # child of node 2 -> 3
        {"selected": ["R1"]},  # records at node 3
    ]
    result, llm = _run(db, replies)
    assert [hit.uid for hit in result.hits] == ["r-parent", "r-child"]
    assert result.hits[0].path == [
        {"node_id": 1, "title": "Корпус"},
        {"node_id": 2, "title": "Родитель"},
    ]
    assert result.hits[1].path[-1] == {"node_id": 3, "title": "Ребёнок"}
    assert [step["action"] for step in result.trace] == [
        "topics", "records", "topics", "records"
    ]
    assert result.reason == "exhausted"


def test_multiple_top_nodes_get_a_synthetic_root(make_kb):
    nodes = [
        {"node_id": 10, "parent_id": None, "title": "Первый", "path": "10"},
        {"node_id": 11, "parent_id": None, "title": "Второй", "path": "11"},
    ]
    records = [
        {"uid": "a", "label": "факт", "summary": "A", "text": "text a", "node_id": 10},
        {"uid": "b", "label": "факт", "summary": "B", "text": "text b", "node_id": 11},
    ]
    db = make_kb(nodes, records)
    result, llm = _run(db, [{"selected": ["C2"]}, {"selected": ["R1"]}])
    assert [hit.uid for hit in result.hits] == ["b"]
    assert result.hits[0].path[0] == {"node_id": None, "title": "Корпус"}
    assert result.hits[0].path[1] == {"node_id": 11, "title": "Второй"}
    assert "Первый" in llm.calls[0]["user"] and "Второй" in llm.calls[0]["user"]
    assert result.visited_nodes == 1  # synthetic root is not a DB node


def test_empty_tree_returns_empty_result(make_kb):
    db = make_kb([], [])
    llm = FakeLLM([])
    result = search_knowledge(db, "что-нибудь", llm)
    assert result.hits == []
    assert result.reason == "empty_tree"
    assert result.llm_calls == 0 and result.visited_nodes == 0
    assert llm.calls == []


# --------------------------------------------------------------------------- #
# Validation / retries / errors
# --------------------------------------------------------------------------- #


def test_semantically_invalid_answer_is_retried(kb):
    replies = [
        {"selected": "C1"},            # invalid shape -> retry
        {"selected": ["C1"]},          # root -> node 2
        {"selected": []},              # node 2: no topics chosen
    ]
    result, llm = _run(kb, replies)
    assert result.hits == []
    assert result.llm_calls == 3
    assert len(llm.calls) == 3
    assert result.reason == "exhausted"
    assert "error" not in result.trace[0]


def test_invalid_answer_twice_skips_branch_and_records_error(kb):
    replies = [
        {"selected": "C1"},
        {"selected": [123]},           # second invalid shape
    ]
    result, llm = _run(kb, replies)
    assert result.hits == []
    assert result.llm_calls == 2
    assert result.reason == "exhausted"
    assert len(result.trace) == 1
    assert result.trace[0]["selected"] == []
    assert "error" in result.trace[0]


def test_llm_error_is_retried_then_succeeds(kb):
    replies = [
        LLMError("временная ошибка"),
        {"selected": ["C1"]},
        {"selected": []},
    ]
    result, llm = _run(kb, replies)
    assert result.hits == []
    assert result.llm_calls == 3
    assert "error" not in result.trace[0]


def test_llm_unavailable_propagates(kb):
    llm = FakeLLM([LLMUnavailable("server is down")])
    with pytest.raises(LLMUnavailable):
        search_knowledge(kb, "запрос", llm)
    assert len(llm.calls) == 1


# --------------------------------------------------------------------------- #
# Budgets / depth / batching
# --------------------------------------------------------------------------- #


def test_llm_call_budget_stops_search(kb):
    replies = [{"selected": ["C1"]}]  # only the root selection fits
    result, llm = _run(kb, replies, max_llm_calls=1)
    assert result.hits == []
    assert result.reason == "llm_budget"
    assert result.llm_calls == 1
    assert len(result.trace) == 1
    assert result.trace[0]["action"] == "topics"


def test_node_budget_stops_before_visiting_child(kb):
    replies = [
        {"selected": ["C1"]},  # root -> 2
        {"selected": ["C1"]},  # node 2 -> 4 (budget already 2 visited)
    ]
    result, llm = _run(kb, replies, max_nodes=2)
    assert result.hits == []
    assert result.reason == "node_budget"
    assert result.visited_nodes == 2
    assert result.llm_calls == 2
    assert [step["action"] for step in result.trace] == ["topics", "topics"]


def test_max_depth_prevents_descending_below_topics(kb):
    replies = [{"selected": ["C1"]}]  # root -> node 2 (depth 1)
    result, llm = _run(kb, replies, max_depth=1)
    assert result.hits == []
    assert result.visited_nodes == 2
    assert result.llm_calls == 1  # no children selection at depth boundary
    assert result.reason == "exhausted"


def test_record_batches_and_remaining_limit(make_kb):
    nodes = [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "path": "1"},
        {"node_id": 2, "parent_id": 1, "title": "Большой лист", "depth": 1, "path": "1/2"},
    ]
    records = [
        {"uid": "a", "label": "факт", "summary": "A", "text": "text a", "node_id": 2},
        {"uid": "b", "label": "факт", "summary": "B", "text": "text b", "node_id": 2},
        {"uid": "c", "label": "закон", "summary": "C", "text": "text c", "node_id": 2},
    ]
    db = make_kb(nodes, records)
    replies = [
        {"selected": ["C1"]},          # root -> leaf 2
        {"selected": ["R1"]},          # batch 1 (a,b) -> a
        {"selected": ["R1"]},          # batch 2 (c) -> c
    ]
    result, llm = _run(db, replies, limit=2, record_batch_size=2)

    assert [hit.uid for hit in result.hits] == ["a", "c"]
    assert result.reason == "limit_reached"
    assert result.llm_calls == 3
    record_calls = [call for call in llm.calls if call["name"] == "records"]
    assert len(record_calls) == 2
    assert "id: R1" in record_calls[0]["user"] and "id: R2" in record_calls[0]["user"]
    assert "id: R1" in record_calls[1]["user"] and "id: R2" not in record_calls[1]["user"]
    assert "не более 2" in record_calls[0]["user"]
    assert "не более 1" in record_calls[1]["user"]


def test_record_text_is_clipped_in_prompt_but_full_in_hit(make_kb, ):
    long_text = "длинный текст " * 80
    nodes = [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "path": "1"},
        {"node_id": 2, "parent_id": 1, "title": "Лист", "depth": 1, "path": "1/2"},
    ]
    records = [
        {"uid": "long", "label": "факт", "summary": "Длинная", "text": long_text, "node_id": 2}
    ]
    db = make_kb(nodes, records)
    result, llm = _run(
        db,
        [{"selected": ["C1"]}, {"selected": ["R1"]}],
        record_text_chars=60,
    )
    assert result.hits[0].text == long_text
    record_prompt = [call["user"] for call in llm.calls if call["name"] == "records"][0]
    assert "…" in record_prompt
    assert long_text not in record_prompt


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


def test_empty_query_is_rejected(kb):
    with pytest.raises(ValueError, match="non-empty"):
        search_knowledge(kb, "   ", FakeLLM([]))


def test_missing_database_raises(tmp_path):
    with pytest.raises(KnowledgeDBError, match="database not found"):
        search_knowledge(tmp_path / "nope.db", "query", FakeLLM([]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0},
        {"max_children": 0},
        {"max_nodes": 0},
        {"max_llm_calls": 0},
        {"max_depth": -1},
        {"record_batch_size": 0},
        {"record_text_chars": 0},
        {"llm_attempts": 0},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)
