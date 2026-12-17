"""Offline tests for ``source.kb.llm`` (transport monkeypatched, no network)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from source.kb import llm as llm_module
from source.kb.llm import (
    CachedLLM,
    LLM,
    LLMError,
    LLMParseError,
    LLMUnavailable,
    extract_json,
    prompt_hash,
)

BASE = "http://127.0.0.1:8080"


class FakeResponse:
    def __init__(self, payload: object) -> None:
        if isinstance(payload, bytes):
            self._body = payload
        elif isinstance(payload, str):
            self._body = payload.encode("utf-8")
        else:
            self._body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.closed = False

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        self.closed = True


def chat_response(content: object) -> FakeResponse:
    return FakeResponse({"choices": [{"message": {"content": content}}]})


def http_error(code: int, body: bytes = b"server error") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        BASE + "/v1/chat/completions",
        code,
        "error",
        {},  # type: ignore[arg-type]
        io.BytesIO(body),
    )


class FakeTransport:
    """Queue of responses/exceptions returned by a patched ``_urlopen``."""

    def __init__(self, items: list[object]) -> None:
        self.items = list(items)
        self.calls: list[dict] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        body = None
        if request.data:
            body = json.loads(request.data.decode("utf-8"))
        self.calls.append(
            {
                "url": request.full_url,
                "method": request.get_method(),
                "headers": {k.lower(): v for k, v in request.header_items()},
                "body": body,
                "timeout": timeout,
            }
        )
        if not self.items:
            raise AssertionError("unexpected extra HTTP call")
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item()
        return item  # type: ignore[return-value]


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch):
    def install(items: list[object]) -> FakeTransport:
        fake = FakeTransport(items)
        monkeypatch.setattr(llm_module, "_urlopen", fake)
        return fake

    return install


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}},
}


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #


def test_extract_json_clean_fenced_prose_and_thinking() -> None:
    payload = {"ok": True, "items": [1, 2, 3]}
    clean = json.dumps(payload)
    assert extract_json(clean) == payload
    assert extract_json(f"```json\n{clean}\n```") == payload
    assert extract_json(f"Вот результат:\n```json\n{clean}\n```\nГотово.") == payload
    assert extract_json(f"Ответ: {clean} — конец") == payload
    assert extract_json(f"<think>сначала подумаю {{не json}}</think>{clean}") == payload
    # A closing think tag may arrive without an opening one.
    assert extract_json(f"рассуждения</think>{clean}") == payload
    # Braces inside JSON strings must not break the balanced scan.
    tricky = {"ok": True, "text": "brace } inside { string"}
    assert extract_json(f"text before {json.dumps(tricky)} after") == tricky


def test_extract_json_rejects_empty_and_non_json() -> None:
    for bad in ("", "   ", "просто текст без json", "<think>только мысли</think>"):
        with pytest.raises(LLMParseError):
            extract_json(bad)


# --------------------------------------------------------------------------- #
# chat_json payload and parsing
# --------------------------------------------------------------------------- #


def test_chat_json_payload_shape_and_result(transport) -> None:
    fake = transport([chat_response('{"ok": true}')])
    llm = LLM(
        base_url="http://127.0.0.1:9999/",
        model="my-model",
        timeout=12.5,
        temperature=0.2,
        seed=7,
        max_tokens=555,
        retries=0,
        think=False,
    )
    result = llm.chat_json(system="sys", user="usr", schema=SCHEMA, name="answer")

    assert result == {"ok": True}
    assert llm.calls == 1
    assert llm.errors == 0
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"] == "http://127.0.0.1:9999/v1/chat/completions"
    assert call["method"] == "POST"
    assert call["timeout"] == 12.5
    assert call["headers"]["content-type"] == "application/json"
    body = call["body"]
    assert body["model"] == "my-model"
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert body["temperature"] == 0.2
    assert body["seed"] == 7
    assert body["top_p"] == 1.0
    assert body["max_tokens"] == 555
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
    }


def test_chat_json_think_flag_and_default_name(transport) -> None:
    fake = transport([chat_response("```json\n{\"ok\": true}\n```")])
    llm = LLM(model="m", think=True, retries=0)
    assert llm.chat_json(system="s", user="u", schema=SCHEMA) == {"ok": True}
    body = fake.calls[0]["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["response_format"]["json_schema"]["name"] == "result"


def test_chat_json_retries_parse_errors_then_succeeds(transport) -> None:
    fake = transport(
        [
            chat_response("не json"),
            chat_response("<think>размышления</think>"),
            chat_response('{"ok": true}'),
        ]
    )
    llm = LLM(model="m", retries=2)
    assert llm.chat_json(system="s", user="u", schema=SCHEMA) == {"ok": True}
    assert len(fake.calls) == 3
    assert llm.calls == 3
    assert llm.errors == 2


def test_chat_json_parse_errors_exhausted(transport) -> None:
    fake = transport([chat_response("bad")] * 3)
    llm = LLM(model="m", retries=2)
    with pytest.raises(LLMParseError):
        llm.chat_json(system="s", user="u", schema=SCHEMA)
    assert len(fake.calls) == 3
    assert llm.calls == 3
    assert llm.errors == 3


def test_chat_json_retries_http_5xx_then_succeeds(transport) -> None:
    fake = transport([http_error(500), chat_response('{"ok": true}')])
    llm = LLM(model="m", retries=1)
    assert llm.chat_json(system="s", user="u", schema=SCHEMA) == {"ok": True}
    assert len(fake.calls) == 2
    assert llm.errors == 1


def test_chat_json_http_5xx_exhausted_is_llm_error(transport) -> None:
    transport([http_error(503), http_error(500), http_error(502)])
    llm = LLM(model="m", retries=2)
    with pytest.raises(LLMError) as info:
        llm.chat_json(system="s", user="u", schema=SCHEMA)
    assert not isinstance(info.value, LLMUnavailable)
    assert llm.calls == 3
    assert llm.errors == 3


def test_chat_json_http_4xx_is_not_retried(transport) -> None:
    fake = transport([http_error(400)])
    llm = LLM(model="m", retries=2)
    with pytest.raises(LLMError) as info:
        llm.chat_json(system="s", user="u", schema=SCHEMA)
    assert not isinstance(info.value, LLMUnavailable)
    assert len(fake.calls) == 1
    assert llm.errors == 1


def test_chat_json_unreachable_is_immediate_unavailable(transport) -> None:
    fake = transport([urllib.error.URLError("connection refused")] * 3)
    llm = LLM(model="m", retries=3)
    with pytest.raises(LLMUnavailable):
        llm.chat_json(system="s", user="u", schema=SCHEMA)
    assert len(fake.calls) == 1
    assert llm.calls == 1
    assert llm.errors == 1


def test_chat_json_timeout_is_immediate_unavailable(transport) -> None:
    fake = transport([TimeoutError("timed out")] * 3)
    llm = LLM(model="m", retries=2)
    with pytest.raises(LLMUnavailable):
        llm.chat_json(system="s", user="u", schema=SCHEMA)
    assert len(fake.calls) == 1


def test_chat_json_response_missing_choices_is_llm_error(transport) -> None:
    transport([FakeResponse({"choices": []}), FakeResponse({"choices": []})])
    llm = LLM(model="m", retries=1)
    with pytest.raises(LLMError) as info:
        llm.chat_json(system="s", user="u", schema=SCHEMA)
    assert not isinstance(info.value, LLMParseError)
    assert llm.calls == 2


# --------------------------------------------------------------------------- #
# ensure_model
# --------------------------------------------------------------------------- #


def test_ensure_model_empty_resolves_first_id(transport) -> None:
    fake = transport(
        [FakeResponse({"data": [{"id": "first-model"}, {"id": "second-model"}]})]
    )
    llm = LLM(base_url=BASE)
    assert llm.ensure_model() == "first-model"
    assert llm.model == "first-model"
    call = fake.calls[0]
    assert call["url"] == BASE + "/v1/models"
    assert call["method"] == "GET"
    assert call["body"] is None


def test_ensure_model_configured_present(transport) -> None:
    transport([FakeResponse({"data": [{"id": "a"}, {"id": "b"}]})])
    llm = LLM(model="b")
    assert llm.ensure_model() == "b"
    assert llm.model == "b"


def test_ensure_model_configured_missing_is_unavailable(transport) -> None:
    transport([FakeResponse({"data": [{"id": "a"}, {"id": "b"}]})])
    llm = LLM(model="nope")
    with pytest.raises(LLMUnavailable):
        llm.ensure_model()
    assert llm.errors == 1


def test_ensure_model_no_models_is_unavailable(transport) -> None:
    for listing in ({"data": []}, {}, []):
        transport([FakeResponse(listing)])
        llm = LLM()
        with pytest.raises(LLMUnavailable):
            llm.ensure_model()


def test_ensure_model_unreachable_is_unavailable(transport) -> None:
    transport([urllib.error.URLError("down")])
    llm = LLM()
    with pytest.raises(LLMUnavailable):
        llm.ensure_model()


def test_ensure_model_http_error_is_unavailable(transport) -> None:
    transport([http_error(500)])
    llm = LLM()
    with pytest.raises(LLMUnavailable):
        llm.ensure_model()


def test_ensure_model_accepts_models_list_shape(transport) -> None:
    transport([FakeResponse({"models": [{"name": "from-models"}]})])
    llm = LLM()
    assert llm.ensure_model() == "from-models"


# --------------------------------------------------------------------------- #
# prompt_hash
# --------------------------------------------------------------------------- #


def test_prompt_hash_stable_and_sensitive() -> None:
    base = prompt_hash(model="m", system="s", user="u", schema=SCHEMA, name="n")
    same = prompt_hash(model="m", system="s", user="u", schema=SCHEMA, name="n")
    assert base == same
    assert len(base) == 64

    variants = [
        prompt_hash(model="m2", system="s", user="u", schema=SCHEMA, name="n"),
        prompt_hash(model="m", system="s2", user="u", schema=SCHEMA, name="n"),
        prompt_hash(model="m", system="s", user="u2", schema=SCHEMA, name="n"),
        prompt_hash(model="m", system="s", user="u", schema={**SCHEMA}, name="n2"),
        prompt_hash(
            model="m",
            system="s",
            user="u",
            schema={**SCHEMA, "title": "x"},
            name="n",
        ),
    ]
    assert base not in variants
    assert len(set(variants)) == len(variants)


def test_prompt_hash_schema_key_order_does_not_matter() -> None:
    schema_a = {"type": "object", "required": ["x"], "properties": {"x": {}}}
    schema_b = {"properties": {"x": {}}, "required": ["x"], "type": "object"}
    a = prompt_hash(model="m", system="s", user="u", schema=schema_a)
    b = prompt_hash(model="m", system="s", user="u", schema=schema_b)
    assert a == b


# --------------------------------------------------------------------------- #
# CachedLLM
# --------------------------------------------------------------------------- #


class FakeInnerLLM:
    def __init__(self, model: str = "", resolved: str = "") -> None:
        self.model = model
        self.resolved = resolved or model
        self.calls: list[dict] = []
        self.ensure_calls = 0
        self.result: object = {"ok": True}

    def ensure_model(self) -> str:
        self.ensure_calls += 1
        if not self.model:
            self.model = self.resolved
        return self.model

    def chat_json(
        self, *, system: str, user: str, schema: dict, name: str = "result"
    ) -> object:
        self.calls.append(
            {"system": system, "user": user, "schema": schema, "name": name}
        )
        return self.result


def test_cached_llm_miss_then_hit() -> None:
    store: dict[str, str] = {}
    puts: list[tuple] = []

    def cache_get(key: str) -> str | None:
        return store.get(key)

    def cache_put(key: str, response: str, *, model: str = "") -> None:
        puts.append((key, response, model))
        store[key] = response

    inner = FakeInnerLLM(model="m1")
    inner.result = {"ok": True, "n": 3}
    cached = CachedLLM(inner, cache_get, cache_put)

    first = cached.chat_json(system="s", user="u", schema=SCHEMA, name="n")
    assert first == {"ok": True, "n": 3}
    assert len(inner.calls) == 1
    assert cached.cache_hits == 0

    expected_key = prompt_hash(
        model="m1", system="s", user="u", schema=SCHEMA, name="n"
    )
    assert len(puts) == 1
    key, raw, model = puts[0]
    assert key == expected_key
    assert json.loads(raw) == {"ok": True, "n": 3}
    assert model == "m1"

    second = cached.chat_json(system="s", user="u", schema=SCHEMA, name="n")
    assert second == {"ok": True, "n": 3}
    assert len(inner.calls) == 1
    assert cached.cache_hits == 1
    assert len(puts) == 1


def test_cached_llm_cache_put_unicode_not_escaped() -> None:
    store: dict[str, str] = {}
    puts: list[str] = []

    def cache_put(key: str, response: str, *, model: str = "") -> None:
        puts.append(response)
        store[key] = response

    inner = FakeInnerLLM(model="m")
    inner.result = {"summary": "русский текст"}
    cached = CachedLLM(inner, store.get, cache_put)
    cached.chat_json(system="s", user="u", schema=SCHEMA)
    assert puts and "русский текст" in puts[0]


def test_cached_llm_different_request_misses() -> None:
    store: dict[str, str] = {}
    inner = FakeInnerLLM(model="m")
    cached = CachedLLM(
        inner, store.get, lambda key, response, *, model="": store.__setitem__(key, response)
    )
    cached.chat_json(system="s", user="u1", schema=SCHEMA)
    cached.chat_json(system="s", user="u2", schema=SCHEMA)
    assert len(inner.calls) == 2
    assert cached.cache_hits == 0


def test_cached_llm_ensure_model_delegates_and_remembers() -> None:
    store: dict[str, str] = {}
    puts: list[tuple[str, str, str]] = []

    def cache_put(key: str, response: str, *, model: str = "") -> None:
        puts.append((key, response, model))
        store[key] = response

    inner = FakeInnerLLM(model="", resolved="resolved-model")
    cached = CachedLLM(inner, store.get, cache_put)

    assert cached.ensure_model() == "resolved-model"
    assert cached.model == "resolved-model"
    assert inner.ensure_calls == 1

    cached.chat_json(system="s", user="u", schema=SCHEMA, name="n")
    expected_key = prompt_hash(
        model="resolved-model", system="s", user="u", schema=SCHEMA, name="n"
    )
    assert puts[0][0] == expected_key
    assert puts[0][2] == "resolved-model"


def test_cached_llm_empty_model_uses_empty_key_model() -> None:
    store: dict[str, str] = {}
    puts: list[tuple[str, str, str]] = []

    def cache_put(key: str, response: str, *, model: str = "") -> None:
        puts.append((key, response, model))
        store[key] = response

    inner = FakeInnerLLM(model="")
    cached = CachedLLM(inner, store.get, cache_put)
    cached.chat_json(system="s", user="u", schema=SCHEMA)
    expected_key = prompt_hash(model="", system="s", user="u", schema=SCHEMA)
    assert puts[0][0] == expected_key
    assert puts[0][2] == ""


def test_cached_llm_ignores_corrupt_cache_entry() -> None:
    store: dict[str, str] = {}
    inner = FakeInnerLLM(model="m")
    inner.result = {"ok": True}

    def cache_get(key: str) -> str | None:
        return store.get(key)

    cached = CachedLLM(
        inner,
        cache_get,
        lambda key, response, *, model="": store.__setitem__(key, response),
    )
    # Key computed internally, so seed the real key with garbage first.
    key = prompt_hash(model="m", system="s", user="u", schema=SCHEMA)
    store[key] = "not json"
    assert cached.chat_json(system="s", user="u", schema=SCHEMA) == {"ok": True}
    assert len(inner.calls) == 1
    assert cached.cache_hits == 0
    assert json.loads(store[key]) == {"ok": True}
