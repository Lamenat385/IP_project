"""Offline tests for the search.py command-line interface."""

from __future__ import annotations

import json

import pytest

from source.tools import cli
from source.tools.llm import LLMUnavailable


class FakeCLILLM:
    script: list = []
    last_kwargs: dict | None = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = dict(kwargs)
        self.ensure_calls = 0
        self._replies = list(type(self).script)

    def ensure_model(self) -> str:
        self.ensure_calls += 1
        return "fake-model"

    def chat_json(self, *, system: str, user: str, schema: dict, name: str = "result"):
        if not self._replies:
            raise AssertionError(f"unexpected model call ({name})")
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.fixture
def simple_db(make_kb):
    nodes = [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "path": "1"},
        {
            "node_id": 2, "parent_id": 1, "title": "Матрицы",
            "summary": "Операции с матрицами", "keywords": ["матрица"],
            "depth": 1, "path": "1/2",
        },
    ]
    records = [
        {
            "uid": "u1",
            "label": "закон",
            "summary": "Умножение матриц",
            "text": "Элемент произведения — сумма произведений.",
            "node_id": 2,
        }
    ]
    return make_kb(nodes, records)


def _install(monkeypatch, replies):
    FakeCLILLM.script = list(replies)
    FakeCLILLM.last_kwargs = None
    monkeypatch.setattr(cli, "LLM", FakeCLILLM)


def _replies_for_one_hit():
    return [{"selected": ["C1"]}, {"selected": ["R1"]}]


def test_json_output_and_llm_flags(simple_db, monkeypatch, capsys):
    _install(monkeypatch, _replies_for_one_hit())
    code = cli.main(
        [
            "--db", str(simple_db),
            "--json",
            "--limit", "3",
            "--max-children", "2",
            "--max-nodes", "7",
            "--max-llm-calls", "5",
            "--max-depth", "2",
            "--record-batch-size", "4",
            "--record-text-chars", "200",
            "--llm-url", "http://example:1234",
            "--model", "my-model",
            "--timeout", "5",
            "--max-tokens", "333",
            "--temperature", "0.1",
            "как умножать матрицы",
        ]
    )
    assert code == 0
    out, err = capsys.readouterr()
    assert err == ""
    payload = json.loads(out)
    assert payload["query"] == "как умножать матрицы"
    assert [hit["uid"] for hit in payload["hits"]] == ["u1"]
    hit = payload["hits"][0]
    assert hit["label"] == "закон"
    assert hit["node_id"] == 2
    assert hit["path"] == [
        {"node_id": 1, "title": "Корпус"},
        {"node_id": 2, "title": "Матрицы"},
    ]
    assert hit["text"] == "Элемент произведения — сумма произведений."
    assert payload["llm_calls"] == 2
    assert payload["reason"] == "exhausted"
    assert len(payload["trace"]) == 2
    assert FakeCLILLM.last_kwargs == {
        "base_url": "http://example:1234",
        "model": "my-model",
        "timeout": 5.0,
        "max_tokens": 333,
        "temperature": 0.1,
    }


def test_text_output_and_trace(simple_db, monkeypatch, capsys):
    _install(monkeypatch, _replies_for_one_hit())
    code = cli.main(["--db", str(simple_db), "--trace", "что такое умножение матриц"])
    assert code == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "Найдено записей: 1" in out
    assert "u1 (закон)" in out
    assert "Матрицы" in out and "Корпус" in out
    assert "Текст: Элемент произведения" in out
    assert "Ход поиска:" in out
    assert "темы" in out and "записи" in out


def test_empty_result_is_success(simple_db, monkeypatch, capsys):
    _install(monkeypatch, [{"selected": []}])
    code = cli.main(["--db", str(simple_db), "нерелевантный запрос"])
    assert code == 0
    out, _ = capsys.readouterr()
    assert "Найдено записей: 0" in out
    assert "Ничего не найдено" in out


def test_empty_result_json(simple_db, monkeypatch, capsys):
    _install(monkeypatch, [{"selected": []}])
    code = cli.main(["--db", str(simple_db), "--json", "нерелевантный запрос"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hits"] == []
    assert payload["reason"] == "exhausted"


def test_missing_db_fails_before_model(tmp_path, monkeypatch, capsys):
    def boom(**kwargs):
        raise AssertionError("LLM must not be constructed for a missing DB")

    monkeypatch.setattr(cli, "LLM", boom)
    code = cli.main(["--db", str(tmp_path / "nope.db"), "запрос"])
    assert code == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "error:" in err and "not found" in err


def test_llm_unavailable_exits_two(simple_db, monkeypatch, capsys):
    _install(monkeypatch, [LLMUnavailable("llama.cpp server is down")])
    # ensure_model succeeds; the failure happens on the first chat_json call
    code = cli.main(["--db", str(simple_db), "запрос"])
    assert code == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "error: llama.cpp server is down" in err


def test_invalid_config_exits_two_before_model(simple_db, monkeypatch, capsys):
    def boom(**kwargs):
        raise AssertionError("LLM must not be constructed for invalid config")

    monkeypatch.setattr(cli, "LLM", boom)
    code = cli.main(["--db", str(simple_db), "--limit", "0", "запрос"])
    assert code == 2
    _, err = capsys.readouterr()
    assert "error: limit must be >= 1" in err


def test_empty_query_exits_two(simple_db, monkeypatch, capsys):
    _install(monkeypatch, [])
    code = cli.main(["--db", str(simple_db), "   "])
    assert code == 2
    _, err = capsys.readouterr()
    assert "error: query must be a non-empty description" in err


def test_unknown_db_is_not_created(simple_db, monkeypatch, capsys):
    _install(monkeypatch, _replies_for_one_hit())
    code = cli.main(["--db", str(simple_db), "--json", "запрос"])
    assert code == 0
    # the CLI only reads the database (no sidecar files from a write connection)
    assert not list(simple_db.parent.glob("kb.db-*"))
