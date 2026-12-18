"""Tests for the stdio MCP server exposing search_knowledge."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from source.tools.llm import LLMError, LLMUnavailable
from source.tools.mcp import (
    MCPSearchServer,
    PROTOCOL_VERSION,
    SERVER_NAME,
    SERVER_VERSION,
    TOOL_NAME,
    serve_stdio,
)

MODULE_ROOT = Path(__file__).resolve().parents[1]


class FakeLLM:
    def __init__(self, replies=None, *, ensure_error=None):
        self.replies = list(replies or [])
        self.ensure_error = ensure_error
        self.ensure_calls = 0
        self.calls = []

    def ensure_model(self) -> str:
        self.ensure_calls += 1
        if self.ensure_error is not None:
            raise self.ensure_error
        return "fake-model"

    def chat_json(self, *, system: str, user: str, schema: dict, name: str = "result"):
        self.calls.append({"name": name, "user": user})
        if not self.replies:
            raise AssertionError(f"unexpected model call ({name})")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.fixture
def simple_db(make_kb):
    nodes = [
        {"node_id": 1, "parent_id": None, "title": "Корпус", "path": "1"},
        {
            "node_id": 2,
            "parent_id": 1,
            "title": "Матрицы",
            "summary": "Операции с матрицами",
            "keywords": ["матрица"],
            "depth": 1,
            "path": "1/2",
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


def _request(request_id, method, params=None):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _initialize(protocol_version="2024-11-05"):
    return _request(
        1,
        "initialize",
        {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    )


def _call_tool(server, arguments, request_id=7):
    return server.handle_message(
        _request(request_id, "tools/call", {"name": TOOL_NAME, "arguments": arguments})
    )


def _hit_replies():
    # root -> child [2] (C1), then records in node 2 -> R1
    return [{"selected": ["C1"]}, {"selected": ["R1"]}]


# --------------------------------------------------------------------------- #
# Lifecycle / basic protocol
# --------------------------------------------------------------------------- #


def test_initialize_echoes_protocol_and_declares_tools(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    response = server.handle_message(_initialize("2024-11-05"))
    assert response["jsonrpc"] == "2.0" and response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == SERVER_NAME
    assert result["serverInfo"]["version"] == SERVER_VERSION
    assert "search_knowledge" in result["instructions"]


def test_initialize_without_version_uses_default(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    response = server.handle_message(
        _request(1, "initialize", {"capabilities": {}, "clientInfo": {"name": "c", "version": "1"}})
    )
    assert response["result"]["protocolVersion"] == PROTOCOL_VERSION


def test_notifications_get_no_response(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}) is None
    assert server.handle_message({"jsonrpc": "2.0", "method": "unknown/notification"}) is None


def test_ping_and_logging_set_level(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    assert server.handle_message(_request(5, "ping"))["result"] == {}
    assert server.handle_message(_request(6, "logging/setLevel", {"level": "debug"}))["result"] == {}


def test_unknown_method_returns_method_not_found(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    response = server.handle_message(_request(9, "resources/list"))
    assert response["id"] == 9
    assert response["error"]["code"] == -32601
    assert "resources/list" in response["error"]["message"]


def test_invalid_json_and_invalid_request(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    parsed = server.handle_raw("{not json")
    assert parsed["id"] is None and parsed["error"]["code"] == -32700
    bad = server.handle_message(["not", "an", "object"])
    assert bad["error"]["code"] == -32600 and bad["id"] is None
    missing_method = server.handle_message({"jsonrpc": "2.0", "id": 3})
    assert missing_method["error"]["code"] == -32600 and missing_method["id"] == 3
    bad_params = server.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": "nope"}
    )
    assert bad_params["error"]["code"] == -32602


# --------------------------------------------------------------------------- #
# tools/list
# --------------------------------------------------------------------------- #


def test_tools_list_exposes_search_knowledge_schema(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    response = server.handle_message(_request(2, "tools/list"))
    tools = response["result"]["tools"]
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "search_knowledge"
    assert tool["title"] and tool["description"]
    schema = tool["inputSchema"]
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["query"]
    props = schema["properties"]
    assert set(props) == {
        "query", "limit", "max_children", "max_nodes", "max_llm_calls",
        "max_depth", "record_batch_size", "record_text_chars",
    }
    assert props["limit"]["type"] == "integer" and props["limit"]["default"] == 10
    assert props["max_depth"]["minimum"] == 0
    assert tool["annotations"]["readOnlyHint"] is True
    # a fresh copy is returned each time
    tools[0]["name"] = "mutated"
    again = server.handle_message(_request(3, "tools/list"))
    assert again["result"]["tools"][0]["name"] == "search_knowledge"


# --------------------------------------------------------------------------- #
# tools/call: success
# --------------------------------------------------------------------------- #


def test_tools_call_returns_search_json(simple_db):
    llm = FakeLLM(_hit_replies())
    server = MCPSearchServer(simple_db, llm)
    response = _call_tool(server, {"query": "как умножать матрицы", "limit": 1})
    result = response["result"]
    assert result["isError"] is False
    assert len(result["content"]) == 1
    block = result["content"][0]
    assert block["type"] == "text"
    payload = json.loads(block["text"])
    assert payload["query"] == "как умножать матрицы"
    assert [hit["uid"] for hit in payload["hits"]] == ["u1"]
    assert payload["hits"][0]["path"] == [
        {"node_id": 1, "title": "Корпус"},
        {"node_id": 2, "title": "Матрицы"},
    ]
    assert payload["hits"][0]["text"] == "Элемент произведения — сумма произведений."
    assert payload["reason"] == "limit_reached"
    assert llm.ensure_calls == 1
    assert [call["name"] for call in llm.calls] == ["topics", "records"]
    # "query" was sent to the model
    assert all("как умножать матрицы" in call["user"] for call in llm.calls)


def test_tools_call_accepts_only_query_and_applies_defaults(simple_db):
    llm = FakeLLM(_hit_replies())
    server = MCPSearchServer(simple_db, llm)
    result = _call_tool(server, {"query": "умножение матриц"})["result"]
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert len(payload["hits"]) == 1
    # default limit 10 -> remaining is 10; prompt says "не более 10"
    record_prompt = [call["user"] for call in llm.calls if call["name"] == "records"][0]
    assert "не более 10" in record_prompt


def test_tools_call_forwards_budgets(simple_db):
    llm = FakeLLM([{"selected": ["C1"]}])  # only root selection fits
    server = MCPSearchServer(simple_db, llm)
    result = _call_tool(
        server,
        {
            "query": "умножение",
            "max_llm_calls": 1,
            "max_nodes": 2,
            "max_children": 1,
            "max_depth": 3,
            "record_batch_size": 5,
            "record_text_chars": 100,
        },
    )["result"]
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert payload["hits"] == []
    assert payload["reason"] == "llm_budget"
    assert payload["llm_calls"] == 1


# --------------------------------------------------------------------------- #
# tools/call: validation errors and runtime errors
# --------------------------------------------------------------------------- #


def test_unknown_tool_is_invalid_params(simple_db):
    llm = FakeLLM()
    server = MCPSearchServer(simple_db, llm)
    response = server.handle_message(
        _request(1, "tools/call", {"name": "other_tool", "arguments": {"query": "x"}})
    )
    assert response["error"]["code"] == -32602
    assert "Unknown tool" in response["error"]["message"]
    assert llm.ensure_calls == 0 and llm.calls == []


def test_missing_tool_name_is_invalid_params(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    response = server.handle_message(_request(1, "tools/call", {"arguments": {"query": "x"}}))
    assert response["error"]["code"] == -32602


@pytest.mark.parametrize(
    "arguments",
    [
        None,
        {},
        {"query": ""},
        {"query": "   "},
        {"query": 123},
        {"query": "x", "unknown": 1},
        {"query": "x", "limit": 0},
        {"query": "x", "limit": 51},
        {"query": "x", "limit": "5"},
        {"query": "x", "limit": True},
        {"query": "x", "max_children": 0},
        {"query": "x", "max_children": 11},
        {"query": "x", "max_nodes": 0},
        {"query": "x", "max_llm_calls": 0},
        {"query": "x", "max_depth": -1},
        {"query": "x", "max_depth": "2"},
        {"query": "x", "record_batch_size": 0},
        {"query": "x", "record_text_chars": 10},
    ],
)
def test_invalid_arguments_return_invalid_params(simple_db, arguments):
    llm = FakeLLM()
    server = MCPSearchServer(simple_db, llm)
    response = _call_tool(server, arguments)
    assert response["error"]["code"] == -32602
    assert llm.ensure_calls == 0 and llm.calls == []


def test_non_object_arguments_are_invalid(simple_db):
    server = MCPSearchServer(simple_db, FakeLLM())
    response = _call_tool(server, ["query"])  # type: ignore[arg-type]
    assert response["error"]["code"] == -32602
    assert "object" in response["error"]["message"]


def test_missing_database_is_a_tool_error(tmp_path):
    llm = FakeLLM()
    server = MCPSearchServer(tmp_path / "nope.db", llm)
    result = _call_tool(server, {"query": "что-нибудь"})["result"]
    assert result["isError"] is True
    assert "database not found" in result["content"][0]["text"]
    assert llm.ensure_calls == 0 and llm.calls == []


def test_model_unavailable_is_a_tool_error(simple_db):
    llm = FakeLLM(ensure_error=LLMUnavailable("llama.cpp server at :8080 is down"))
    server = MCPSearchServer(simple_db, llm)
    result = _call_tool(server, {"query": "умножение"})["result"]
    assert result["isError"] is True
    assert "llama.cpp server" in result["content"][0]["text"]


def test_model_failure_during_search_is_a_tool_error(simple_db):
    llm = FakeLLM([LLMUnavailable("gone")])
    server = MCPSearchServer(simple_db, llm)
    result = _call_tool(server, {"query": "умножение"})["result"]
    assert result["isError"] is True
    assert "gone" in result["content"][0]["text"]


# --------------------------------------------------------------------------- #
# stdio transport
# --------------------------------------------------------------------------- #


def test_serve_stdio_round_trip(simple_db):
    llm = FakeLLM(_hit_replies())
    server = MCPSearchServer(simple_db, llm)
    lines_in = [
        json.dumps(_initialize(), ensure_ascii=False),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(_request(2, "tools/list")),
        json.dumps(_request(3, "ping")),
        "",
        "{broken",
        json.dumps(
            _request(4, "tools/call", {"name": TOOL_NAME, "arguments": {"query": "умножение", "limit": 1}}),
            ensure_ascii=False,
        ),
    ]
    stdin = io.StringIO("\n".join(lines_in) + "\n")
    stdout = io.StringIO()
    assert serve_stdio(server, stdin, stdout) == 0
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [line.get("id") for line in lines] == [1, 2, 3, None, 4]
    assert lines[0]["result"]["protocolVersion"] == "2024-11-05"
    assert lines[1]["result"]["tools"][0]["name"] == "search_knowledge"
    assert lines[2]["result"] == {}
    assert lines[3]["error"]["code"] == -32700
    payload = json.loads(lines[4]["result"]["content"][0]["text"])
    assert payload["hits"][0]["uid"] == "u1"


def test_mcp_server_subprocess_protocol(simple_db, tmp_path):
    messages = [
        _initialize("2024-11-05"),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        _request(2, "tools/list"),
        _request(3, "ping"),
        _request(4, "tools/call", {"name": "nope", "arguments": {}}),
    ]
    stdin_text = "\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + "\n"
    completed = subprocess.run(
        [sys.executable, str(MODULE_ROOT / "mcp_server.py"), "--db", str(simple_db)],
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    responses = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    assert [r.get("id") for r in responses] == [1, 2, 3, 4]
    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[1]["result"]["tools"][0]["name"] == "search_knowledge"
    assert responses[2]["result"] == {}
    assert responses[3]["error"]["code"] == -32602
    # stdout contains protocol JSON only; diagnostics, if any, go to stderr
    assert all("jsonrpc" in r for r in responses)
