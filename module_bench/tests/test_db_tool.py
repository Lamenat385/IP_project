from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from source.bench.db_tool import (
    SearchKnowledgeTool,
    _import_module_tools,
    _normalize_hits,
    fts_query_expression,
)


def test_fts_query_expression_is_safe() -> None:
    expression = fts_query_expression("эллипс, фокусы AND OR NOT 0/0 ёж")
    assert '"эллипс"*' in expression
    assert '"фокусы"*' in expression
    assert "AND" not in expression.replace('"AND"*', "")
    assert " OR " in expression
    assert fts_query_expression("эллипс фокусы эллипс") == '"эллипс"* OR "фокусы"*'
    assert fts_query_expression(" , ! ") == ""


def test_simulated_search_finds_records_without_model(sample_db: Path) -> None:
    tool = SearchKnowledgeTool(sample_db, simulated=True, default_limit=3)
    result = tool.call({"query": "эллипс фокусы", "limit": 5})
    assert result["tool"] == "search_knowledge"
    assert result["simulated"] is True
    assert result["mode"] == "simulated_fts"
    assert result["items"]
    assert any(item["uid"] == "uid-ellipse" for item in result["items"])
    ellipse = next(item for item in result["items"] if item["uid"] == "uid-ellipse")
    assert ellipse["label"] == "факт"
    assert "эллипс" in ellipse["summary"].lower()
    assert ellipse["node_title"]

    limit_result = tool.call({"query": "предел неопределенность", "limit": 1})
    assert len(limit_result["items"]) == 1
    assert limit_result["limit"] == 1
    assert limit_result["items"][0]["uid"] == "uid-limit"

    error = tool.call({"query": "  "})
    assert "error" in error
    assert error["items"] == []


def test_simulated_search_missing_db_returns_error_payload(tmp_path: Path) -> None:
    tool = SearchKnowledgeTool(tmp_path / "missing.db", simulated=True)
    result = tool.call({"query": "эллипс"})
    assert "error" in result
    assert result["items"] == []
    assert result["simulated"] is True


@dataclass
class FakeHit:
    uid: str
    label: str
    summary: str
    text: str
    node_title: str
    path: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "label": self.label,
            "summary": self.summary,
            "text": self.text,
            "node_title": self.node_title,
            "path": self.path,
        }


@dataclass
class FakeResult:
    hits: list[FakeHit]
    llm_calls: int = 3
    visited_nodes: int = 4
    reason: str = "limit_reached"

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": "test",
            "hits": [hit.as_dict() for hit in self.hits],
            "trace": [],
            "llm_calls": self.llm_calls,
            "visited_nodes": self.visited_nodes,
            "reason": self.reason,
        }


def test_real_wrapper_uses_injected_search_fn(sample_db: Path) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_search(db_path, query, llm, *, config):
        calls.append((Path(db_path), query, llm, config))
        return FakeResult(
            hits=[
                FakeHit(
                    uid="uid-ellipse",
                    label="факт",
                    summary="Эллипс",
                    text="x²/a² + y²/b² = 1",
                    node_title="Эллипс",
                    path=[
                        {"node_id": 1, "title": "Корпус"},
                        {"node_id": 10, "title": "Эллипс, гипербола и парабола"},
                    ],
                )
            ]
        )

    sentinel_llm = object()
    tool = SearchKnowledgeTool(
        sample_db,
        llm=sentinel_llm,
        simulated=False,
        default_limit=5,
        search_fn=fake_search,
        search_config="fake-config",
    )
    result = tool.call({"query": "каноническое уравнение эллипса", "limit": 4})
    assert result["tool"] == "search_knowledge"
    assert result["simulated"] is False
    assert result["mode"] == "search_knowledge"
    assert result["limit"] == 4
    assert result["llm_calls"] == 3
    assert result["visited_nodes"] == 4
    assert result["reason"] == "limit_reached"
    assert result["items"][0]["path"] == ["Корпус", "Эллипс, гипербола и парабола"]
    assert result["items"][0]["uid"] == "uid-ellipse"
    assert calls == [(sample_db, "каноническое уравнение эллипса", sentinel_llm, "fake-config")]


def test_real_wrapper_imports_module_tools_with_keyword_config(monkeypatch, sample_db: Path) -> None:
    import source.bench.db_tool as db_tool_module

    captured: dict[str, Any] = {}

    class FakeSearchConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            captured["config_kwargs"] = kwargs

    def fake_search(db_path, query, llm, *, config):
        captured["call"] = (db_path, query, llm, config)
        return FakeResult(hits=[FakeHit("u", "факт", "s", "t", "N", [])])

    monkeypatch.setattr(
        db_tool_module,
        "_import_module_tools",
        lambda: (FakeSearchConfig, fake_search, None),
    )
    sentinel_llm = object()
    tool = SearchKnowledgeTool(sample_db, llm=sentinel_llm, simulated=False, default_limit=3)
    result = tool.call({"query": "эллипс", "limit": 4})
    assert result["items"][0]["uid"] == "u"
    assert captured["config_kwargs"]["limit"] == 4
    assert captured["config_kwargs"]["max_nodes"] == 30
    assert captured["call"][0] == sample_db
    assert captured["call"][1] == "эллипс"
    assert captured["call"][2] is sentinel_llm
    assert isinstance(captured["call"][3], FakeSearchConfig)
    # Следующий вызов с другим limit получает свою конфигурацию.
    tool.call({"query": "предел", "limit": 2})
    assert captured["config_kwargs"]["limit"] == 2


def test_real_wrapper_reports_error_without_llm(sample_db: Path) -> None:
    tool = SearchKnowledgeTool(sample_db, llm=None, simulated=False, search_fn=None)
    result = tool.call({"query": "эллипс"})
    assert "error" in result
    assert "llm" in result["error"]
    assert result["items"] == []


def test_normalize_hits_handles_dicts_and_titles() -> None:
    items = _normalize_hits(
        [
            {"uid": "u1", "label": "закон", "summary": "s", "text": "t", "path": [{"title": "A"}, {"title": "B"}]},
            FakeHit("u2", "факт", "s2", "t2", "N", ["C", "D"]),
        ]
    )
    assert items[0]["path"] == ["A", "B"]
    assert items[1]["path"] == ["C", "D"]
    assert items[1]["uid"] == "u2"


def test_module_tools_import_is_available() -> None:
    SearchConfig, search_knowledge, _ = _import_module_tools()
    config = SearchConfig(limit=3, max_children=2, max_nodes=10, max_llm_calls=8)
    assert config.limit == 3
    assert callable(search_knowledge)
