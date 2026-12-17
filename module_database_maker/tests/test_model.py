"""Tests for response parsing and the llama.cpp HTTP client (CONTRACT 6.6).

No network is touched: ``parse_response`` is pure and the extractor tests patch
the module-level ``_urlopen`` transport with a fake that records every request
and returns canned JSON (or raises connection/HTTP errors).
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

import source.model as model_module
from source.model import (
    Extractor,
    ModelError,
    ModelParseError,
    ModelReply,
    ModelUnavailable,
    parse_response,
)
from source.prompts import RECORDS_SCHEMA, SYSTEM_PROMPT

THINK_OPEN = "<" + "think"
THINK_CLOSE = "</" + "think>"


def _record_dict(**overrides: object) -> dict:
    payload = {
        "label": "факт",
        "summary": "Признак делимости на три",
        "text": "Число делится на 3 тогда и только тогда, когда сумма его цифр делится на 3.",
        "block_id": "B000042",
    }
    payload.update(overrides)
    return payload


def _payload(*records: dict) -> str:
    return json.dumps({"records": list(records)}, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# parse_response: accepted shapes
# --------------------------------------------------------------------------- #


def test_parse_clean_json_object():
    records = parse_response(_payload(_record_dict()))
    assert len(records) == 1
    assert records[0].label == "факт"
    assert records[0].block_id == "B000042"


def test_parse_fenced_json():
    content = "```json\n" + _payload(_record_dict()) + "\n```"
    records = parse_response(content)
    assert len(records) == 1


def test_parse_json_inside_prose():
    content = "Вот результат извлечения:\n" + _payload(_record_dict()) + "\nГотово."
    records = parse_response(content)
    assert [record.block_id for record in records] == ["B000042"]


def test_parse_think_wrapped_response():
    content = f"{THINK_OPEN}\nДумаю над блоком...\n{THINK_CLOSE}\n" + _payload(_record_dict())
    records = parse_response(content)
    assert len(records) == 1


def test_parse_think_wrapped_fenced_json():
    content = f"{THINK_OPEN}рассуждение{THINK_CLOSE}\n```json\n" + _payload(_record_dict()) + "\n```"
    assert len(parse_response(content)) == 1


def test_parse_dangling_think_opening_tag_is_stripped():
    content = f"{THINK_OPEN}\nнезакрытое рассуждение\n" + _payload(_record_dict())
    assert len(parse_response(content)) == 1


def test_parse_bare_list():
    content = json.dumps([_record_dict(), _record_dict(block_id="B000043")], ensure_ascii=False)
    records = parse_response(content)
    assert [record.block_id for record in records] == ["B000042", "B000043"]


def test_parse_bare_list_wrapped_in_prose():
    content = "Вот ответ:\n" + json.dumps([_record_dict()], ensure_ascii=False) + "\nГотово"
    records = parse_response(content)
    assert [record.block_id for record in records] == ["B000042"]


def test_parse_skips_json_that_is_not_a_records_payload():
    # The first candidate is valid JSON but has no "records" key; the bare
    # array after it must still be accepted.
    content = (
        'Модель ответила: {"answer": 1}\n'
        "А вот записи:\n" + json.dumps([_record_dict()], ensure_ascii=False)
    )
    assert [record.block_id for record in parse_response(content)] == ["B000042"]


def test_parse_skips_a_candidate_with_a_broken_record():
    broken = json.dumps([_record_dict(summary="")], ensure_ascii=False)
    valid = json.dumps([_record_dict(block_id="B000043")], ensure_ascii=False)
    content = f"Первый вариант: {broken}\nИсправленный вариант: {valid}\n"
    records = parse_response(content)
    assert [record.block_id for record in records] == ["B000043"]


def test_parse_recovers_a_payload_after_an_unclosed_earlier_object():
    # One missing brace makes every later payload nested inside the broken
    # object at bracket level.  The balanced spans are still tried.
    valid = _payload(_record_dict(block_id="B000044"))
    content = '{"oops": [1, 2, and then\n' + valid
    assert [record.block_id for record in parse_response(content)] == ["B000044"]


def test_parse_recovers_a_bare_array_nested_in_a_broken_blob():
    valid = json.dumps([_record_dict(block_id="B000045")], ensure_ascii=False)
    content = "модель начала с мусора {\"x\": [\n" + valid
    assert [record.block_id for record in parse_response(content)] == ["B000045"]


def test_parse_empty_list_and_empty_records_are_valid():
    assert parse_response("[]") == []
    assert parse_response('{"records": []}') == []
    assert parse_response(f"{THINK_OPEN}шум{THINK_CLOSE}\n[]") == []


def test_parse_strips_surrounding_whitespace_in_fields():
    content = _payload(_record_dict(summary="  Признак  ", text="  Текст  ", block_id=" B000042 "))
    record = parse_response(content)[0]
    assert record.summary == "Признак"
    assert record.text == "Текст"
    assert record.block_id == "B000042"


# --------------------------------------------------------------------------- #
# parse_response: rejected shapes
# --------------------------------------------------------------------------- #


_GARBAGE = [
    "",
    "   \n\t ",
    "это не JSON",
    "{oops}",
    "123",
    '{"answer": 1}',
    '{"records": "много"}',
    '{"records": {}}',
    '{"records": [1]}',
    '{"records": [{"label": "факт", "summary": "s", "text": "t"}]}',
    '{"records": [{"label": "", "summary": "s", "text": "t", "block_id": "B1"}]}',
    '{"records": [{"label": "факт", "summary": 5, "text": "t", "block_id": "B1"}]}',
    '{"records": [{"label": "факт", "summary": "  ", "text": "t", "block_id": "B1"}]}',
    THINK_OPEN + "только рассуждение" + THINK_CLOSE,
]


@pytest.mark.parametrize("content", _GARBAGE)
def test_parse_garbage_raises_model_parse_error(content):
    with pytest.raises(ModelParseError):
        parse_response(content)


def test_parse_all_candidates_broken_raises_with_the_last_error():
    content = json.dumps(
        {"records": [_record_dict(summary="")]}, ensure_ascii=False
    )
    with pytest.raises(ModelParseError) as error:
        parse_response(content)
    assert "cannot parse model response as JSON" in str(error.value)
    assert error.value.__cause__ is not None


@pytest.mark.parametrize("content", [None, 42, ["records"], {"records": []}])
def test_parse_non_string_raises_model_parse_error(content):
    with pytest.raises(ModelParseError):
        parse_response(content)  # type: ignore[arg-type]


def test_parse_error_hierarchy():
    assert issubclass(ModelParseError, ModelError)
    assert issubclass(ModelError, RuntimeError)
    assert issubclass(ModelUnavailable, RuntimeError)


def test_model_reply_defaults():
    reply = ModelReply()
    assert reply.records == []
    assert reply.raw == ""
    assert reply.thinking == ""
    assert reply.prompt_tokens is None
    assert reply.eval_tokens is None
    assert reply.latency_s == 0.0


# --------------------------------------------------------------------------- #
# Extractor with a fake (offline) HTTP transport
# --------------------------------------------------------------------------- #


class _Events:
    def __init__(self) -> None:
        self.items: list[tuple[str, dict]] = []

    def emit(self, event: str, **fields: object) -> None:
        self.items.append((event, dict(fields)))


class _FakeResponse:
    def __init__(self, payload: object) -> None:
        if isinstance(payload, bytes):
            self._raw = payload
        elif isinstance(payload, str):
            self._raw = payload.encode("utf-8")
        else:
            self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class _FakeTransport:
    """Drop-in for ``source.model._urlopen``: records requests, pops replies."""

    def __init__(self, *items: object) -> None:
        self.requests: list[dict] = []
        self._items = list(items)

    def push(self, item: object) -> None:
        self._items.append(item)

    def __call__(self, request, timeout=None):  # noqa: ANN001, ANN201
        body = None
        if request.data is not None:
            raw = request.data
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            body = json.loads(raw)
        self.requests.append(
            {
                "method": request.get_method(),
                "url": request.full_url,
                "headers": {key.lower(): value for key, value in request.header_items()},
                "body": body,
                "timeout": timeout,
            }
        )
        if not self._items:
            raise AssertionError(
                f"unexpected HTTP request: {request.get_method()} {request.full_url}"
            )
        item = self._items.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, _FakeResponse):
            return item
        return _FakeResponse(item)


def _chat_response(
    content: str,
    *,
    reasoning: str | None = None,
    prompt_tokens: int | None = 111,
    completion_tokens: int | None = 22,
) -> dict:
    message: dict[str, object] = {"content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    payload: dict[str, object] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }
        ],
    }
    usage: dict[str, object] = {}
    if prompt_tokens is not None:
        usage["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        usage["completion_tokens"] = completion_tokens
    if usage:
        payload["usage"] = usage
    return payload


def _models_response(*ids: str) -> dict:
    return {
        "object": "list",
        "data": [{"id": model_id, "object": "model", "owned_by": "llamacpp"} for model_id in ids],
    }


@pytest.fixture
def fake_transport(monkeypatch):
    """Install a fresh :class:`_FakeTransport` and return it."""

    def install(*items: object) -> _FakeTransport:
        transport = _FakeTransport(*items)
        monkeypatch.setattr(model_module, "_urlopen", transport)
        return transport

    return install


def _extractor(config_factory, **overrides: object):
    options: dict[str, object] = {"model": "server-model", "retries": 0}
    options.update(overrides)
    cfg = config_factory(**options)
    events = _Events()
    extractor = Extractor(cfg, None, events)
    return extractor, events, cfg


def _window(make_block):
    return [
        make_block("B000041", "контекст до"),
        make_block("B000042", "центральный текст блока"),
        make_block("B000043", "контекст после"),
    ]


def test_extract_sends_openai_compatible_chat_request(
    config_factory, make_block, fake_transport
):
    content = _payload(_record_dict())
    transport = fake_transport(
        _chat_response(content, reasoning="шум"),
    )
    extractor, events, _cfg = _extractor(
        config_factory,
        temperature=0.25,
        seed=7,
        num_predict=512,
        think=False,
    )

    reply = extractor.extract(_window(make_block), "B000042")

    assert isinstance(reply, ModelReply)
    assert [record.block_id for record in reply.records] == ["B000042"]
    assert reply.raw == content
    assert reply.thinking == "шум"
    assert reply.prompt_tokens == 111
    assert reply.eval_tokens == 22
    assert reply.latency_s >= 0.0
    assert [event for event, _ in events.items][-1] == "model_call"

    assert len(transport.requests) == 1
    request = transport.requests[0]
    assert request["method"] == "POST"
    assert request["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert request["headers"]["content-type"] == "application/json"
    assert request["timeout"] == 300.0

    body = request["body"]
    assert body["model"] == "server-model"
    assert body["temperature"] == 0.25
    assert body["seed"] == 7
    assert body["top_p"] == 1.0
    assert body["max_tokens"] == 512
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "records",
            "strict": True,
            "schema": RECORDS_SCHEMA,
        },
    }
    assert "think" not in body
    assert "options" not in body
    roles = [message["role"] for message in body["messages"]]
    assert roles == ["system", "user"]
    assert body["messages"][0]["content"] == SYSTEM_PROMPT
    assert "ЦЕНТРАЛЬНЫЙ" in body["messages"][1]["content"]


def test_extract_enables_thinking_via_chat_template_kwargs(
    config_factory, make_block, fake_transport
):
    transport = fake_transport(_chat_response(_payload(_record_dict())))
    extractor, _events, _cfg = _extractor(config_factory, think=True)

    reply = extractor.extract(_window(make_block), "B000042")

    assert len(reply.records) == 1
    body = transport.requests[0]["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "think" not in body
    assert "options" not in body


def test_extract_strips_inline_think_and_tolerates_missing_usage(
    config_factory, make_block, fake_transport
):
    content = f"{THINK_OPEN}рассуждение{THINK_CLOSE}\n" + _payload(_record_dict())
    transport = fake_transport(
        _chat_response(content, prompt_tokens=None, completion_tokens=None)
    )
    extractor, _events, _cfg = _extractor(config_factory)

    reply = extractor.extract(_window(make_block), "B000042")

    assert [record.block_id for record in reply.records] == ["B000042"]
    assert reply.thinking == ""
    assert reply.prompt_tokens is None
    assert reply.eval_tokens is None
    assert len(transport.requests) == 1


def test_reasoning_content_only_reply_names_the_num_predict_fix(
    config_factory, make_block, fake_transport
):
    # With --think and a small --num-predict the whole budget goes to
    # reasoning and message.content stays empty.
    fake_transport(_chat_response("", reasoning="долгие рассуждения"))
    extractor, _events, _cfg = _extractor(config_factory, think=True, num_predict=2048)

    with pytest.raises(ModelParseError) as error:
        extractor.extract(_window(make_block), "B000042")

    message = str(error.value)
    assert "reasoning text" in message
    assert "--num-predict" in message
    assert "2048" in message
    assert "--no-think" in message
    assert extractor.calls == 1


def test_inline_think_only_reply_names_the_num_predict_fix(
    config_factory, make_block, fake_transport
):
    content = f"{THINK_OPEN}долгие рассуждения{THINK_CLOSE}"
    fake_transport(_chat_response(content))
    extractor, _events, _cfg = _extractor(config_factory, think=True)

    with pytest.raises(ModelParseError) as error:
        extractor.extract(_window(make_block), "B000042")

    message = str(error.value)
    assert "reasoning text" in message
    assert "--num-predict" in message
    assert "--no-think" in message


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_http_error_includes_status_and_body_snippet(
    config_factory, make_block, fake_transport, status
):
    error = urllib.error.HTTPError(
        "http://127.0.0.1:8080/v1/chat/completions",
        status,
        "Server Error",
        {},
        io.BytesIO(b'{"error":{"message":"bad json_schema"}}'),
    )
    fake_transport(error)
    extractor, events, _cfg = _extractor(config_factory)

    with pytest.raises(ModelError) as excinfo:
        extractor.extract(_window(make_block), "B000042")

    message = str(excinfo.value)
    assert str(status) in message
    assert "bad json_schema" in message
    assert "llama.cpp server" in message
    assert [event for event, _ in events.items][-1] == "model_error"


def test_ensure_model_http_error_includes_snippet_as_unavailable(
    config_factory, fake_transport
):
    error = urllib.error.HTTPError(
        "http://127.0.0.1:8080/v1/models",
        500,
        "Internal Server Error",
        {},
        io.BytesIO(b"model loading failed"),
    )
    fake_transport(error)
    extractor, _events, _cfg = _extractor(config_factory)

    with pytest.raises(ModelUnavailable) as excinfo:
        extractor.ensure_model()

    message = str(excinfo.value)
    assert "500" in message
    assert "model loading failed" in message


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError(ConnectionRefusedError("connection refused")),
        urllib.error.URLError("Name or service not known"),
        TimeoutError("timed out"),
    ],
)
def test_connection_failure_raises_model_unavailable(
    config_factory, fake_transport, failure
):
    transport = fake_transport(failure)
    extractor, _events, _cfg = _extractor(config_factory)

    with pytest.raises(ModelUnavailable) as excinfo:
        extractor.ensure_model()

    message = str(excinfo.value)
    assert "cannot reach llama.cpp server at http://127.0.0.1:8080" in message
    assert "start it with: llama-server -m <model.gguf> --port 8080" in message
    assert transport.requests[0]["method"] == "GET"
    assert transport.requests[0]["url"] == "http://127.0.0.1:8080/v1/models"


def test_connection_failure_during_extract_raises_model_unavailable(
    config_factory, make_block, fake_transport
):
    failure = urllib.error.URLError(ConnectionRefusedError("connection refused"))
    transport = fake_transport(failure, failure)
    extractor, _events, _cfg = _extractor(config_factory, retries=1)

    with pytest.raises(ModelUnavailable) as excinfo:
        extractor.extract(_window(make_block), "B000042")

    assert "cannot reach llama.cpp server at http://127.0.0.1:8080" in str(excinfo.value)
    assert extractor.calls == 2
    assert len(transport.requests) == 2


def test_ensure_model_auto_resolves_empty_model_from_models_endpoint(
    config_factory, make_block, fake_transport
):
    transport = fake_transport(
        _models_response("org/model.gguf"),
        _chat_response(_payload(_record_dict())),
    )
    extractor, events, cfg = _extractor(config_factory, model="")

    extractor.ensure_model()

    assert cfg.model == "org/model.gguf"
    assert transport.requests[0]["method"] == "GET"
    assert transport.requests[0]["url"] == "http://127.0.0.1:8080/v1/models"
    assert transport.requests[0]["body"] is None
    assert [event for event, _ in events.items] == ["model_ready"]
    assert events.items[0][1]["model"] == "org/model.gguf"

    reply = extractor.extract(_window(make_block), "B000042")
    assert len(reply.records) == 1
    assert transport.requests[1]["body"]["model"] == "org/model.gguf"


def test_ensure_model_auto_resolution_uses_first_listed_id(
    config_factory, fake_transport
):
    fake_transport(_models_response("first.gguf", "second.gguf"))
    extractor, _events, cfg = _extractor(config_factory, model="")

    extractor.ensure_model()

    assert cfg.model == "first.gguf"


@pytest.mark.parametrize(
    "listing",
    [
        {"models": [{"model": "a.gguf"}, {"name": "b.gguf"}]},
        {"models": [{"id": "a.gguf"}, {"model": "b.gguf"}]},
    ],
)
def test_models_endpoint_tolerates_models_shape(
    config_factory, fake_transport, listing
):
    fake_transport(listing)
    extractor, _events, cfg = _extractor(config_factory, model="b.gguf")

    extractor.ensure_model()

    assert cfg.model == "b.gguf"


def test_explicit_unknown_model_lists_available(config_factory, fake_transport):
    fake_transport(_models_response("a.gguf", "b.gguf"))
    extractor, _events, cfg = _extractor(config_factory, model="missing.gguf")

    with pytest.raises(ModelUnavailable) as excinfo:
        extractor.ensure_model()

    message = str(excinfo.value)
    assert "missing.gguf" in message
    assert "a.gguf" in message
    assert "b.gguf" in message
    assert "available" in message
    assert cfg.model == "missing.gguf"


def test_explicit_listed_model_is_accepted(config_factory, fake_transport):
    fake_transport(_models_response("a.gguf", "b.gguf"))
    extractor, events, cfg = _extractor(config_factory, model="b.gguf")

    extractor.ensure_model()

    assert cfg.model == "b.gguf"
    assert [event for event, _ in events.items] == ["model_ready"]


@pytest.mark.parametrize("listing", [{"data": []}, {"models": []}, {"data": [{}]}])
def test_empty_model_list_raises_unavailable(config_factory, fake_transport, listing):
    fake_transport(listing)
    extractor, _events, cfg = _extractor(config_factory, model="")

    with pytest.raises(ModelUnavailable) as excinfo:
        extractor.ensure_model()

    message = str(excinfo.value)
    assert "no model" in message
    assert "/v1/models" in message
    assert cfg.model == ""


def test_invalid_json_reply_raises_model_error(
    config_factory, make_block, fake_transport
):
    fake_transport(_FakeResponse(b"<html>not json</html>"))
    extractor, _events, _cfg = _extractor(config_factory)

    with pytest.raises(ModelError) as excinfo:
        extractor.extract(_window(make_block), "B000042")

    message = str(excinfo.value)
    assert "invalid JSON" in message
    assert "not json" in message


def test_extract_retries_after_a_parse_error(
    config_factory, make_block, fake_transport
):
    good = _payload(_record_dict())
    transport = fake_transport(
        _chat_response("не json"),
        _chat_response(good),
    )
    extractor, events, _cfg = _extractor(config_factory)
    extractor.cfg.retries = 1

    reply = extractor.extract(_window(make_block), "B000042")

    assert len(reply.records) == 1
    assert extractor.calls == 2
    assert len(transport.requests) == 2
    names = [event for event, _ in events.items]
    assert "model_parse_error" in names
    assert "model_call" in names


def test_extract_raises_model_error_after_transport_failures(
    config_factory, make_block, fake_transport
):
    fake_transport(RuntimeError("boom"))
    extractor, events, _cfg = _extractor(config_factory)

    with pytest.raises(ModelError) as error:
        extractor.extract(_window(make_block), "B000042")

    assert "failed after 1 attempt" in str(error.value)
    assert [event for event, _ in events.items][-1] == "model_error"


def test_extract_raises_parse_error_after_retries(
    config_factory, make_block, fake_transport
):
    fake_transport(_chat_response("не json"))
    extractor, _events, _cfg = _extractor(config_factory)

    with pytest.raises(ModelParseError):
        extractor.extract(_window(make_block), "B000042")

    assert extractor.calls == 1


def test_repair_requires_at_least_one_record(
    config_factory, make_block, fake_transport
):
    transport = fake_transport(_chat_response('{"records": []}'))
    extractor, _events, _cfg = _extractor(config_factory)
    window = [make_block("B000042", "центральный текст")]

    with pytest.raises(ModelParseError):
        extractor.repair(
            window,
            "B000042",
            model_module.ModelRecord(label="факт", summary="s", text="t", block_id="B000042"),
            ["E_TEXT_SHORT: коротко"],
        )
    assert len(transport.requests) == 1
