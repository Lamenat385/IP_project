"""Minimal client for a llama.cpp OpenAI-compatible server (stdlib only).

Used by ``module_tools`` to ask the model which topics to descend into and
which records to pick.  The transport mirrors ``module_database_maker``'s
client: ``GET /v1/models`` for the model id and
``POST /v1/chat/completions`` with a strict JSON schema.
"""

from __future__ import annotations

import http.client
import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

_THINK_OPEN = "<" + "think"
_THINK_CLOSE = "</" + "think>"
_THINK_RE = re.compile(
    re.escape(_THINK_OPEN) + r"\b[^>]*>.*?" + re.escape(_THINK_CLOSE),
    re.DOTALL | re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(re.escape(_THINK_OPEN) + r"\b[^>]*>", re.IGNORECASE)

_START_HINT = "llama-server -m <model.gguf> --port 8080"


class LLMError(RuntimeError):
    """A model call failed after retries."""


class LLMUnavailable(LLMError):
    """The server is unreachable or the configured model is not served."""


class LLMParseError(LLMError):
    """The model reply is not valid JSON."""


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #


def _strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_RE.sub(" ", text)
    if _THINK_CLOSE in cleaned:
        cleaned = cleaned[cleaned.rfind(_THINK_CLOSE) + len(_THINK_CLOSE):]
    elif _THINK_OPEN.lower() in cleaned.lower():
        cleaned = _THINK_OPEN_RE.sub(" ", cleaned)
    return cleaned


def _json_spans(text: str) -> list[str]:
    pairs: list[tuple[int, int]] = []
    stack: list[tuple[str, int]] = []
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append((char, index))
        elif char in "}]":
            if not stack:
                continue
            opener, start = stack.pop()
            if (opener == "{" and char != "}") or (opener == "[" and char != "]"):
                stack.clear()
                continue
            pairs.append((start, index + 1))
    pairs.sort(key=lambda pair: (pair[0], -(pair[1] - pair[0])))
    spans: list[str] = []
    for start, end in pairs:
        span = text[start:end]
        if span not in spans:
            spans.append(span)
    return spans


def _json_candidates(text: str) -> list[str]:
    stripped = text.strip()
    candidates = [stripped]
    for span in _json_spans(stripped):
        if span not in candidates:
            candidates.append(span)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        stop = stripped.rfind(closer)
        if start != -1 and stop > start:
            candidate = stripped[start:stop + 1]
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def extract_json(content: str) -> Any:
    """Extract and parse JSON from a model reply (clean/fenced/prose/think)."""

    if not isinstance(content, str) or not content.strip():
        raise LLMParseError("empty model response")
    text = _strip_thinking(content)
    if not text.strip():
        raise LLMParseError("model response contains only thinking text")

    last_error: Exception | None = None
    for candidate in _json_candidates(text):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            continue
    snippet = text.strip().replace("\n", " ")[:200]
    raise LLMParseError(f"cannot parse model response as JSON: {snippet!r}") from last_error


# --------------------------------------------------------------------------- #
# HTTP transport
# --------------------------------------------------------------------------- #


def _urlopen(request: urllib.request.Request, timeout: float) -> Any:
    """Thin wrapper so tests can monkeypatch the network."""

    return urllib.request.urlopen(request, timeout=timeout)


def _unreachable(base_url: str, exc: BaseException) -> LLMUnavailable:
    return LLMUnavailable(
        f"cannot reach llama.cpp server at {base_url}; "
        f"start it with: {_START_HINT} ({exc})"
    )


def _body_snippet(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read()
    except Exception:  # noqa: BLE001 - a broken error body must not mask the error
        raw = b""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw or "")
    snippet = " ".join(text.split())
    return snippet[:300] + "..." if len(snippet) > 300 else snippet


def _request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> Any:
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        response = _urlopen(request, timeout=timeout)
        try:
            raw = response.read()
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    except urllib.error.HTTPError as exc:
        snippet = _body_snippet(exc)
        detail = f"HTTP {exc.code}"
        if snippet:
            detail = f"{detail}: {snippet}"
        error = LLMError(
            f"llama.cpp server at {base_url} returned {detail} for {method} {path}"
        )
        error.retryable = not (400 <= int(exc.code or 0) < 500)  # type: ignore[attr-defined]
        raise error from exc
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as exc:
        raise _unreachable(base_url, exc) from exc

    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = " ".join(text.split())[:300]
        raise LLMError(
            f"llama.cpp server at {base_url} returned invalid JSON "
            f"for {method} {path}: {snippet!r}"
        ) from exc


def _model_ids(payload: Any) -> list[str]:
    candidates: list[Any] = []
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            candidates.extend(data)
        models = payload.get("models")
        if isinstance(models, list):
            candidates.extend(models)
    elif isinstance(payload, list):
        candidates.extend(payload)

    ids: list[str] = []
    for item in candidates:
        if isinstance(item, str):
            value: Any = item
        elif isinstance(item, dict):
            value = item.get("id") or item.get("model") or item.get("name")
        else:
            value = (
                getattr(item, "id", None)
                or getattr(item, "model", None)
                or getattr(item, "name", None)
            )
        if isinstance(value, str):
            value = value.strip()
            if value and value not in ids:
                ids.append(value)
    return ids


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


class LLM:
    """Small client for a llama.cpp server with strict JSON-schema answers."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "",
        timeout: float = 120.0,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 1024,
        retries: int = 2,
        think: bool = False,
    ) -> None:
        self.base_url: str = str(base_url or "http://127.0.0.1:8080").rstrip("/")
        self.model: str = str(model or "")
        self.timeout: float = float(timeout)
        self.temperature: float = float(temperature)
        self.seed: int = int(seed)
        self.max_tokens: int = int(max_tokens)
        self.retries: int = int(retries)
        self.think: bool = bool(think)
        self.calls: int = 0
        self.errors: int = 0

    def ensure_model(self) -> str:
        """Resolve ``model`` against ``/v1/models`` and remember the id."""

        try:
            listing = _request_json(self.base_url, "GET", "/v1/models", None, self.timeout)
        except LLMUnavailable:
            self.errors += 1
            raise
        except LLMError as exc:
            self.errors += 1
            raise LLMUnavailable(str(exc)) from exc

        available = _model_ids(listing)
        if not available:
            self.errors += 1
            raise LLMUnavailable(
                f"llama.cpp server at {self.base_url} reports no model in "
                f"/v1/models; load one with: {_START_HINT}"
            )
        configured = self.model.strip()
        if not configured:
            self.model = available[0]
        elif configured not in available:
            self.errors += 1
            raise LLMUnavailable(
                f"model {configured!r} is not served by llama.cpp at "
                f"{self.base_url}; available: {', '.join(available)}"
            )
        else:
            self.model = configured
        return self.model

    def _payload(
        self, *, system: str, user: str, schema: dict, name: str
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "seed": self.seed,
            "top_p": 1.0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.think},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
        }

    def _chat_once(
        self, *, system: str, user: str, schema: dict, name: str
    ) -> Any:
        payload = self._payload(system=system, user=user, schema=schema, name=name)
        response = _request_json(
            self.base_url, "POST", "/v1/chat/completions", payload, self.timeout
        )
        choices = _field(response, "choices", [])
        if not isinstance(choices, list) or not choices:
            raise LLMError("llama.cpp response has no choices")
        choice = choices[0]
        message = _field(choice, "message", {}) or {}
        content = _field(message, "content", "") or ""
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise LLMParseError(
                f"model response content must be a string, got {type(content).__name__}"
            )
        return extract_json(content)

    def chat_json(
        self, *, system: str, user: str, schema: dict, name: str = "result"
    ) -> Any:
        """Ask the model for a JSON answer; retry parse/5xx failures."""

        attempts = max(0, int(self.retries)) + 1
        last_error: LLMError | None = None
        for attempt in range(1, attempts + 1):
            self.calls += 1
            try:
                return self._chat_once(system=system, user=user, schema=schema, name=name)
            except LLMUnavailable as exc:
                self.errors += 1
                logger.warning("llm unavailable: name=%s error=%s", name, exc)
                raise
            except LLMParseError as exc:
                self.errors += 1
                last_error = exc
                logger.warning(
                    "llm parse error: name=%s attempt=%d/%d error=%s",
                    name, attempt, attempts, exc,
                )
                continue
            except LLMError as exc:
                self.errors += 1
                last_error = exc
                logger.warning(
                    "llm call failed: name=%s attempt=%d/%d error=%s",
                    name, attempt, attempts, exc,
                )
                if not getattr(exc, "retryable", True):
                    raise
                continue
        assert last_error is not None
        raise last_error
