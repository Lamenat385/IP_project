from __future__ import annotations

from source.bench.client import DryRunModel, LLMClient, extract_json


def test_extract_json_variants() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('Вот ответ: {"a": 3} — готово') == {"a": 3}
    assert extract_json("[1, 2, 3]") == [1, 2, 3]
    try:
        extract_json("не json")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка")


def test_llm_client_chat_and_chat_json_without_network(monkeypatch) -> None:
    client = LLMClient(base_url="http://127.0.0.1:8080/v1", model="test-model")
    assert client.base_url == "http://127.0.0.1:8080"

    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "retrieve_chunks", "arguments": '{"query": "эллипс", "top_k": 2}'},
                            }
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "content": "Итоговый ответ",
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"correctness": 5, "verdict": "correct"}\n```',
                    }
                }
            ]
        },
    ]
    captured: list[tuple[str, object, str]] = []

    def fake_request(path, payload=None, method="POST"):
        captured.append((path, payload, method))
        return responses.pop(0)

    monkeypatch.setattr(client, "_request_json", fake_request)

    first = client.chat([{"role": "user", "content": "вопрос"}], tools=[{"type": "function"}])
    assert first.content == ""
    assert len(first.tool_calls) == 1
    assert first.tool_calls[0].name == "retrieve_chunks"
    assert first.tool_calls[0].arguments == {"query": "эллипс", "top_k": 2}
    assert captured[0][0] == "/v1/chat/completions"
    assert captured[0][1]["tools"] == [{"type": "function"}]

    second = client.chat([{"role": "user", "content": "вопрос"}])
    assert second.content == "Итоговый ответ"
    assert second.tool_calls == []

    parsed = client.chat_json(system="s", user="u", schema={"type": "object"}, name="bench_judgment")
    assert parsed == {"correctness": 5, "verdict": "correct"}
    assert captured[-1][1]["response_format"]["type"] == "json_schema"
    assert captured[-1][1]["response_format"]["json_schema"]["name"] == "bench_judgment"


def test_llm_client_ensure_model_from_models_endpoint(monkeypatch) -> None:
    client = LLMClient()
    captured = []

    def fake_request(path, payload=None, method="POST"):
        captured.append((path, method))
        return {"data": [{"id": "Qwen-Test"}]}

    monkeypatch.setattr(client, "_request_json", fake_request)
    assert client.ensure_model() == "Qwen-Test"
    assert captured == [("/v1/models", "GET")]
    assert client.ensure_model() == "Qwen-Test"
    assert len(captured) == 1


def test_dry_run_model_calls_tool_once_then_final() -> None:
    model = DryRunModel()
    tools = [
        {
            "type": "function",
            "function": {"name": "retrieve_chunks", "description": "d", "parameters": {"type": "object"}},
        }
    ]
    messages = [{"role": "user", "content": "Найдите эллипс"}]
    first = model.chat(messages, tools=tools)
    assert first.tool_calls and first.tool_calls[0].name == "retrieve_chunks"
    assert first.tool_calls[0].arguments["top_k"] == 5
    messages += [
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "tool", "tool_call_id": "x", "content": "{}"},
    ]
    second = model.chat(messages, tools=tools)
    assert second.tool_calls == []
    assert second.content.startswith("DRY-RUN")

    clean = model.chat(messages[:1], tools=None)
    assert clean.tool_calls == []
    assert clean.content.startswith("DRY-RUN")
