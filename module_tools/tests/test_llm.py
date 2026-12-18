"""Offline tests for the llama.cpp client used by module_tools."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from source.tools import llm as llm_module
from source.tools.llm import LLM, LLMError, LLMParseError, LLMUnavailable, extract_json
from source.tools.prompts import SELECT_SCHEMA


class FakeResponse:
    def __init__(self, payload: object) -> None:
        self._data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.closed = False
        self.read_called = False

    def read(self) -> bytes:
        self.read_called = True
        return self._data

    def close(self) -> None:
        self.closed = True


def _completion(content: str) -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }


def _patch(monkeypatch, handler):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return handler(request)

    monkeypatch.setattr(llm_module, "_urlopen", fake_urlopen)
    return calls


def _payload(request) -> dict:
    return json.loads(request.data.decode("utf-8"))


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #


def test_extract_json_variants():
    assert extract_json('{"selected": []}') == {"selected": []}
    assert extract_json('```json\n{"selected": ["C1"]}\n```') == {"selected": ["C1"]}
    assert extract_json('Вот ответ: {"selected": ["C1"]} спасибо') == {"selected": ["C1"]}
    assert extract_json('<think>думаю {"x": 1}</think>{"selected": ["R2"]}') == {
        "selected": ["R2"]
    }


@pytest.mark.parametrize("content", ["", "   ", "просто текст", "<think>только размышления</think>"])
def test_extract_json_rejects_bad_content(content):
    with pytest.raises(LLMParseError):
        extract_json(content)


# --------------------------------------------------------------------------- #
# ensure_model
# --------------------------------------------------------------------------- #


def test_ensure_model_picks_first_model(monkeypatch):
    def handler(request):
        assert request.get_method() == "GET"
        assert request.full_url.endswith("/v1/models")
        return FakeResponse({"models": [{"model": "first-model"}, {"name": "second"}]})

    _patch(monkeypatch, handler)
    client = LLM()
    assert client.ensure_model() == "first-model"
    assert client.model == "first-model"
    assert client.calls == 0


def test_ensure_model_accepts_configured_model(monkeypatch):
    _patch(monkeypatch, lambda request: FakeResponse({"data": [{"id": "m1"}, {"id": "m2"}]}))
    client = LLM(model="m2")
    assert client.ensure_model() == "m2"


def test_ensure_model_rejects_unknown_model(monkeypatch):
    _patch(monkeypatch, lambda request: FakeResponse({"data": [{"id": "m1"}]}))
    with pytest.raises(LLMUnavailable, match="not served"):
        LLM(model="missing").ensure_model()


def test_ensure_model_reports_empty_server(monkeypatch):
    _patch(monkeypatch, lambda request: FakeResponse({"data": []}))
    with pytest.raises(LLMUnavailable, match="reports no model"):
        LLM().ensure_model()


def test_ensure_model_unavailable(monkeypatch):
    def handler(request):
        raise urllib.error.URLError("refused")

    _patch(monkeypatch, handler)
    with pytest.raises(LLMUnavailable, match="cannot reach"):
        LLM().ensure_model()


# --------------------------------------------------------------------------- #
# chat_json
# --------------------------------------------------------------------------- #


def test_chat_json_payload_and_reply(monkeypatch):
    def handler(request):
        assert request.get_method() == "POST"
        assert request.full_url.endswith("/v1/chat/completions")
        return FakeResponse(_completion('{"selected": ["C1"]}'))

    calls = _patch(monkeypatch, handler)
    client = LLM(model="m1", timeout=12.5, temperature=0.2, seed=7, max_tokens=256)
    result = client.chat_json(
        system="система", user="вопрос", schema=SELECT_SCHEMA, name="topics"
    )
    assert result == {"selected": ["C1"]}
    assert client.calls == 1
    assert len(calls) == 1
    request, timeout = calls[0]
    assert timeout == 12.5
    payload = _payload(request)
    assert payload["model"] == "m1"
    assert payload["messages"] == [
        {"role": "system", "content": "система"},
        {"role": "user", "content": "вопрос"},
    ]
    assert payload["temperature"] == 0.2
    assert payload["seed"] == 7
    assert payload["max_tokens"] == 256
    assert payload["top_p"] == 1.0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "topics", "strict": True, "schema": SELECT_SCHEMA},
    }


def test_chat_json_retries_parse_errors(monkeypatch):
    replies = iter(["не json", '{"selected": ["R1"]}'])

    def handler(request):
        return FakeResponse(_completion(next(replies)))

    _patch(monkeypatch, handler)
    client = LLM(model="m1", retries=1)
    assert client.chat_json(system="s", user="u", schema=SELECT_SCHEMA) == {
        "selected": ["R1"]
    }
    assert client.calls == 2
    assert client.errors == 1


def test_chat_json_exhausts_parse_retries(monkeypatch):
    _patch(monkeypatch, lambda request: FakeResponse(_completion("не json")))
    client = LLM(model="m1", retries=1)
    with pytest.raises(LLMParseError):
        client.chat_json(system="s", user="u", schema=SELECT_SCHEMA)
    assert client.calls == 2
    assert client.errors == 2


def test_chat_json_unavailable_is_not_retried(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        raise urllib.error.URLError("connection refused")

    _patch(monkeypatch, handler)
    client = LLM(model="m1", retries=5)
    with pytest.raises(LLMUnavailable):
        client.chat_json(system="s", user="u", schema=SELECT_SCHEMA)
    assert client.calls == 1
    assert len(calls) == 1
    assert client.errors == 1


def test_chat_json_4xx_is_not_retried(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad"}')
        )

    _patch(monkeypatch, handler)
    client = LLM(model="m1", retries=3)
    with pytest.raises(LLMError, match="HTTP 400"):
        client.chat_json(system="s", user="u", schema=SELECT_SCHEMA)
    assert client.calls == 1
    assert len(calls) == 1


def test_chat_json_5xx_is_retried(monkeypatch):
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            raise urllib.error.HTTPError(
                request.full_url, 503, "Unavailable", {}, io.BytesIO(b"down")
            )
        return FakeResponse(_completion('{"selected": []}'))

    _patch(monkeypatch, handler)
    client = LLM(model="m1", retries=1)
    assert client.chat_json(system="s", user="u", schema=SELECT_SCHEMA) == {"selected": []}
    assert client.calls == 2


def test_chat_json_rejects_missing_choices(monkeypatch):
    _patch(monkeypatch, lambda request: FakeResponse({"choices": []}))
    with pytest.raises(LLMError, match="no choices"):
        LLM(model="m1", retries=0).chat_json(system="s", user="u", schema=SELECT_SCHEMA)
