"""Tests for response parsing and the Ollama wrapper (CONTRACT 6.6).

No network is touched: ``parse_response`` is pure and the extractor tests use a
fake client object injected in place of the real one.
"""

from __future__ import annotations

import json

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
        "label": "факт/закон",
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
    assert records[0].label == "факт/закон"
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
    '{"records": [{"label": "факт/закон", "summary": "s", "text": "t"}]}',
    '{"records": [{"label": "", "summary": "s", "text": "t", "block_id": "B1"}]}',
    '{"records": [{"label": "факт/закон", "summary": 5, "text": "t", "block_id": "B1"}]}',
    '{"records": [{"label": "факт/закон", "summary": "  ", "text": "t", "block_id": "B1"}]}',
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
# Extractor with a fake (offline) client
# --------------------------------------------------------------------------- #


class _Events:
    def __init__(self) -> None:
        self.items: list[tuple[str, dict]] = []

    def emit(self, event: str, **fields: object) -> None:
        self.items.append((event, dict(fields)))


class _FakeClient:
    def __init__(self, responses: list[object], models: tuple[str, ...] = ("qwen3.5:4b",)) -> None:
        self._responses = list(responses)
        self._models = models
        self.chat_kwargs: list[dict] = []
        self.list_calls = 0

    def list(self):
        self.list_calls += 1
        return {"models": [{"model": name} for name in self._models]}

    def chat(self, **kwargs):
        self.chat_kwargs.append(kwargs)
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _response(content: str, *, thinking: str = "") -> dict:
    return {
        "message": {"content": content, "thinking": thinking},
        "prompt_eval_count": 111,
        "eval_count": 22,
    }


def _extractor(config_factory, responses: list[object]):
    cfg = config_factory(model="qwen3.5:4b", retries=0)
    events = _Events()
    extractor = Extractor(cfg, None, events)
    extractor._client = _FakeClient(responses)  # noqa: SLF001 - injected fake
    return extractor, events


def test_ensure_model_fails_without_the_ollama_package(config_factory, monkeypatch):
    monkeypatch.setattr(model_module, "Client", None)
    extractor = Extractor(config_factory(), None, None)
    with pytest.raises(ModelUnavailable):
        extractor.ensure_model()


def test_ensure_model_reports_a_missing_model(config_factory):
    extractor, _ = _extractor(config_factory, [])
    extractor._client = _FakeClient([], models=("llama3:8b",))  # noqa: SLF001
    with pytest.raises(ModelUnavailable) as error:
        extractor.ensure_model()
    assert "ollama pull qwen3.5:4b" in str(error.value)


def test_ensure_model_accepts_an_installed_model(config_factory):
    extractor, events = _extractor(config_factory, [])
    extractor.ensure_model()
    assert extractor._client.list_calls == 1  # noqa: SLF001
    assert [event for event, _ in events.items] == ["model_ready"]


def test_extract_calls_ollama_with_contract_options(config_factory, make_block):
    content = _payload(_record_dict())
    extractor, events = _extractor(config_factory, [_response(content, thinking="шум")])
    window = [
        make_block("B000041", "контекст до"),
        make_block("B000042", "центральный текст блока"),
        make_block("B000043", "контекст после"),
    ]

    reply = extractor.extract(window, "B000042")

    assert isinstance(reply, ModelReply)
    assert [record.block_id for record in reply.records] == ["B000042"]
    assert reply.raw == content
    assert reply.thinking == "шум"
    assert reply.prompt_tokens == 111
    assert reply.eval_tokens == 22
    assert reply.latency_s >= 0.0

    kwargs = extractor._client.chat_kwargs[0]  # noqa: SLF001
    assert kwargs["model"] == "qwen3.5:4b"
    assert kwargs["format"] == RECORDS_SCHEMA
    assert kwargs["think"] is False
    roles = [message["role"] for message in kwargs["messages"]]
    assert roles == ["system", "user"]
    assert kwargs["messages"][0]["content"] == SYSTEM_PROMPT
    assert "ЦЕНТРАЛЬНЫЙ" in kwargs["messages"][1]["content"]
    options = kwargs["options"]
    assert options["temperature"] == 0.0
    assert options["seed"] == 42
    assert options["num_ctx"] == 16384
    assert options["num_predict"] == 2048
    assert options["top_p"] == 1.0

    assert [event for event, _ in events.items][-1] == "model_call"


def test_thinking_only_reply_names_the_num_predict_fix(config_factory, make_block):
    # Real behaviour of qwen3.5:4b with --think and num_predict=2048: the whole
    # budget goes to reasoning and message.content stays empty.
    extractor, _ = _extractor(config_factory, [_response("", thinking="долгие рассуждения")])
    extractor.cfg.think = True

    window = [make_block("B000042", "центральный текст блока")]
    with pytest.raises(ModelParseError) as error:
        extractor.extract(window, "B000042")

    message = str(error.value)
    assert "reasoning text" in message
    assert "--num-predict" in message
    assert "--no-think" in message


def test_extract_retries_after_a_parse_error(config_factory, make_block):
    extractor, events = _extractor(config_factory, [])
    extractor.cfg.retries = 1
    good = _payload(_record_dict())
    extractor._client = _FakeClient([_response("не json"), _response(good)])  # noqa: SLF001

    window = [make_block("B000042", "центральный текст блока")]
    reply = extractor.extract(window, "B000042")

    assert len(reply.records) == 1
    assert extractor.calls == 2
    assert len(extractor._client.chat_kwargs) == 2  # noqa: SLF001
    names = [event for event, _ in events.items]
    assert "model_parse_error" in names
    assert "model_call" in names


def test_extract_raises_model_error_after_transport_failures(config_factory, make_block):
    extractor, events = _extractor(config_factory, [_response("")])
    extractor._client = _FakeClient([RuntimeError("boom")])  # noqa: SLF001
    with pytest.raises(ModelError) as error:
        extractor.extract([make_block("B000042", "центральный текст блока")], "B000042")
    assert "failed after 1 attempt" in str(error.value)
    assert [event for event, _ in events.items][-1] == "model_error"


def test_extract_raises_parse_error_after_retries(config_factory, make_block):
    extractor, _ = _extractor(config_factory, [_response("не json")])
    with pytest.raises(ModelParseError):
        extractor.extract([make_block("B000042", "центральный текст блока")], "B000042")
    assert extractor.calls == 1


def test_repair_requires_at_least_one_record(config_factory, make_block):
    extractor, _ = _extractor(config_factory, [_response('{"records": []}')])
    window = [make_block("B000042", "центральный текст")]
    with pytest.raises(ModelParseError):
        extractor.repair(
            window,
            "B000042",
            model_module.ModelRecord(label="факт/закон", summary="s", text="t", block_id="B000042"),
            ["E_TEXT_SHORT: коротко"],
        )