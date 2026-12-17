"""llama.cpp client for the knowledge tree: JSON calls, retries and caching.

Only the Python standard library is used.  The module talks to a running
llama.cpp server through its OpenAI-compatible HTTP API:

* ``GET /v1/models`` resolves the loaded model (:meth:`LLM.ensure_model`);
* ``POST /v1/chat/completions`` asks for a strict JSON-schema answer and
  extracts the JSON payload from the model reply (:meth:`LLM.chat_json`).

``_urlopen`` is a module-level thin wrapper around
:func:`urllib.request.urlopen` so tests can monkeypatch the transport without
touching the network.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# Built by concatenation so that this source file never contains a literal
# closing think tag that some tooling could misinterpret.
_THINK_OPEN = "<" + "think"
_THINK_CLOSE = "</" + "think>"
_THINK_RE = re.compile(
    re.escape(_THINK_OPEN) + r"\b[^>]*>.*?" + re.escape(_THINK_CLOSE),
    re.DOTALL | re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(re.escape(_THINK_OPEN) + r"\b[^>]*>", re.IGNORECASE)

#: Hint shown when the server is unreachable.
_START_HINT = "llama-server -m <model.gguf> --port 8080"


class LLMError(RuntimeError):
    """A model call failed after all retries."""


class LLMUnavailable(LLMError):
    """The llama.cpp server is unreachable or the configured model is not served."""


class LLMParseError(LLMError):
    """The model answered with something that is not valid JSON."""


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #


def _strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` blocks, including dangling opening tags."""

    if not text:
        return ""
    cleaned = _THINK_RE.sub(" ", text)
    if _THINK_CLOSE in cleaned:
        cleaned = cleaned[cleaned.rfind(_THINK_CLOSE) + len(_THINK_CLOSE):]
    elif _THINK_OPEN.lower() in cleaned.lower():
        cleaned = _THINK_OPEN_RE.sub(" ", cleaned)
    return cleaned


def _json_spans(text: str) -> list[str]:
    """Balanced JSON-looking spans (objects and arrays) in ``text``, in order.

    String literals are respected, so a brace inside a JSON string does not
    break the scan.  Spans are ordered by their start position, longest first
    at the same start, so the outermost payload is tried before its inner
    parts.
    """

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
                # Mismatched brackets: everything opened so far is unusable.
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
    """Return plausible JSON substrings, most specific first."""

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
    """Extract and parse the JSON payload from one model reply.

    Accepts a clean JSON document, a ```json fenced block, prose around the
    payload and ``<think>...</think>`` blocks before the answer.  Raises
    :class:`LLMParseError` when no candidate parses.
    """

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
    raise LLMParseError(
        f"cannot parse model response as JSON: {snippet!r}"
    ) from last_error


# --------------------------------------------------------------------------- #
# HTTP transport (stdlib urllib)
# --------------------------------------------------------------------------- #


def _urlopen(request: urllib.request.Request, timeout: float) -> Any:
    """Thin wrapper around :func:`urllib.request.urlopen` so tests can patch it."""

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
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw or "")
    snippet = " ".join(text.split())
    if len(snippet) > 300:
        snippet = snippet[:300] + "..."
    return snippet


def _request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> Any:
    """Send one JSON request and decode the JSON reply.

    Connection-level failures raise :class:`LLMUnavailable`.  HTTP errors,
    malformed JSON replies and other transport failures raise
    :class:`LLMError`; HTTP 4xx errors are marked non-retryable.
    """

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
            f"llama.cpp server at {base_url} returned {detail} "
            f"for {method} {path}"
        )
        # Client errors are permanent (bad request, unknown model, ...); 5xx
        # and other server failures are retried by the caller.
        error.retryable = not (400 <= int(exc.code or 0) < 500)  # type: ignore[attr-defined]
        raise error from exc
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as exc:
        raise _unreachable(base_url, exc) from exc

    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = " ".join(text.split())[:300]
        raise LLMError(
            f"llama.cpp server at {base_url} returned invalid JSON "
            f"for {method} {path}: {snippet!r}"
        ) from exc


def _model_ids(payload: Any) -> list[str]:
    """Extract model ids from ``/v1/models`` responses in either known shape."""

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
# LLM client
# --------------------------------------------------------------------------- #


class LLM:
    """Small client for a llama.cpp server with strict JSON-schema answers."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "",
        timeout: float = 300.0,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 3072,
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

    # -- infrastructure ---------------------------------------------------

    def ensure_model(self) -> str:
        """Resolve ``model`` against ``/v1/models`` and fail early if unusable.

        An empty ``model`` selects the first id reported by the server and
        writes it back into :attr:`model`; a non-empty value must be listed.
        Returns the resolved model id.
        """

        try:
            listing = _request_json(
                self.base_url, "GET", "/v1/models", None, self.timeout
            )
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
            logger.info(
                "model resolved from llama.cpp server: %s (url=%s)",
                self.model,
                self.base_url,
            )
        elif configured not in available:
            self.errors += 1
            listed = ", ".join(available)
            raise LLMUnavailable(
                f"model {configured!r} is not served by llama.cpp at "
                f"{self.base_url}; available: {listed}"
            )
        else:
            self.model = configured
            logger.info(
                "llama.cpp model ready: %s (url=%s)", configured, self.base_url
            )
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
                "json_schema": {
                    "name": name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }

    def _chat_once(
        self, *, system: str, user: str, schema: dict, name: str
    ) -> Any:
        payload = self._payload(system=system, user=user, schema=schema, name=name)
        response = _request_json(
            self.base_url,
            "POST",
            "/v1/chat/completions",
            payload,
            self.timeout,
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
                f"model response content must be a string, "
                f"got {type(content).__name__}"
            )
        return extract_json(content)

    def chat_json(
        self, *, system: str, user: str, schema: dict, name: str = "result"
    ) -> Any:
        """Ask the model for a JSON answer matching ``schema``.

        Parse failures and retryable transport/HTTP 5xx errors are retried
        ``retries`` times (so ``retries + 1`` attempts in total).  A connection
        failure raises :class:`LLMUnavailable` immediately without retrying.
        """

        attempts = max(0, int(self.retries)) + 1
        last_error: LLMError | None = None

        for attempt in range(1, attempts + 1):
            self.calls += 1
            try:
                return self._chat_once(
                    system=system, user=user, schema=schema, name=name
                )
            except LLMUnavailable as exc:
                self.errors += 1
                logger.warning(
                    "llm unavailable: name=%s attempt=%d/%d error=%s",
                    name, attempt, attempts, exc,
                )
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

        message = f"llm call {name!r} failed after {attempts} attempt(s): {last_error}"
        if isinstance(last_error, LLMParseError):
            raise LLMParseError(message) from last_error
        raise LLMError(message) from last_error


# --------------------------------------------------------------------------- #
# Prompt hash and cache wrapper
# --------------------------------------------------------------------------- #


def prompt_hash(
    *, model: str, system: str, user: str, schema: dict, name: str = "result"
) -> str:
    """Stable SHA-256 hash of one logical LLM request."""

    blob = json.dumps(
        {
            "model": model or "",
            "system": system,
            "user": user,
            "schema": schema,
            "name": name,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_MISS = object()


class CachedLLM:
    """Cache wrapper around :class:`LLM` keyed by :func:`prompt_hash`.

    ``cache_get`` / ``cache_put`` are injected callables (normally
    ``Store.cache_get`` / ``Store.cache_put``), so this module stays free of
    storage imports.
    """

    def __init__(
        self,
        llm: LLM,
        cache_get: Callable[[str], str | None],
        cache_put: Callable[..., None],
    ) -> None:
        self.llm = llm
        self.cache_get = cache_get
        self.cache_put = cache_put
        self.cache_hits: int = 0
        self.model: str = ""

    def ensure_model(self) -> str:
        """Delegate model resolution to the inner client and remember the id."""

        resolved = self.llm.ensure_model()
        self.model = str(resolved or "")
        return self.model

    def _current_model(self) -> str:
        return str(getattr(self.llm, "model", "") or "") or self.model

    def chat_json(
        self, *, system: str, user: str, schema: dict, name: str = "result"
    ) -> Any:
        model = self._current_model()
        key = prompt_hash(
            model=model, system=system, user=user, schema=schema, name=name
        )
        cached = self.cache_get(key)
        if cached is not None:
            try:
                result = json.loads(cached)
            except (TypeError, ValueError):
                logger.warning("ignoring corrupt cached llm response for key %s", key)
            else:
                self.cache_hits += 1
                return result

        result = self.llm.chat_json(
            system=system, user=user, schema=schema, name=name
        )
        self.cache_put(
            key,
            json.dumps(result, ensure_ascii=False),
            model=model or "",
        )
        return result
