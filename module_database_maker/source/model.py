"""llama.cpp client: model discovery, HTTP calls, retries and parsing.

Only the Python standard library is used.  The extractor talks to a running
llama.cpp server through its OpenAI-compatible HTTP API: ``GET /v1/models``
resolves the single loaded model and ``POST /v1/chat/completions`` asks for a
strict JSON-schema answer.  Context size is a server-side setting and is not
part of the request.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .prompts import (
    RECORDS_SCHEMA,
    SYSTEM_PROMPT,
    build_repair_prompt,
    build_user_prompt,
)
from .schema import Block, ModelRecord

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from .config import Config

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


class ModelUnavailable(RuntimeError):
    """The llama.cpp server is unreachable or the configured model is not served."""


class ModelError(RuntimeError):
    """A model call failed after all retries."""


class ModelParseError(ModelError):
    """The model answered with something that is not a valid records payload."""


@dataclass
class ModelReply:
    """One successful (and parseable) model answer."""

    records: list[ModelRecord] = field(default_factory=list)
    raw: str = ""
    thinking: str = ""
    prompt_tokens: int | None = None
    eval_tokens: int | None = None
    latency_s: float = 0.0


def _strip_thinking(text: str) -> str:
    """Remove think blocks, including a dangling opening tag."""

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
    break the scan.  Every balanced pair is recorded, not only roots: a payload
    nested inside an earlier unclosed brace (``{"oops": ... [{"records": ...}]}``)
    must still be offered to ``parse_response``.  Spans are ordered by their
    start position, longest first at the same start, so the outermost payload
    is tried before its inner parts.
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


def _payload_records(payload: Any) -> list[Any]:
    if isinstance(payload, dict):
        if "records" not in payload:
            raise ModelParseError(
                f"JSON object has no 'records' key: {sorted(payload)[:10]}"
            )
        items = payload["records"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ModelParseError(
            f"expected a JSON object or array, got {type(payload).__name__}"
        )
    if not isinstance(items, list):
        raise ModelParseError(
            f"'records' must be an array, got {type(items).__name__}"
        )
    return items


def _record_from_item(item: Any, index: int) -> ModelRecord:
    if not isinstance(item, dict):
        raise ModelParseError(
            f"record #{index} must be a JSON object, got {type(item).__name__}"
        )
    values: dict[str, str] = {}
    for key in ("label", "summary", "text", "block_id"):
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ModelParseError(
                f"record #{index}: field {key!r} must be a non-empty string"
            )
        values[key] = value.strip()
    return ModelRecord(**values)


def parse_response(content: str) -> list[ModelRecord]:
    """Turn model output into records (CONTRACT 6.6).

    Accepts ``{"records": [...]}`` or a bare array, tolerates think blocks,
    ```json fences and prose around the payload.  Every candidate substring is
    tried in turn: a candidate that is valid JSON but has a malformed record is
    skipped instead of aborting the whole parse.  The first fully valid payload
    wins; when none is valid ``ModelParseError`` is raised with the last error
    as its cause.  An empty array is valid.
    """

    if not isinstance(content, str) or not content.strip():
        raise ModelParseError("empty model response")

    text = _strip_thinking(content)
    if not text.strip():
        raise ModelParseError("model response contains only thinking text")

    last_error: Exception | None = None
    for candidate in _json_candidates(text):
        try:
            payload = json.loads(candidate)
            items = _payload_records(payload)
            return [
                _record_from_item(item, index) for index, item in enumerate(items)
            ]
        except (ModelParseError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            continue

    snippet = text.strip().replace("\n", " ")[:200]
    raise ModelParseError(
        f"cannot parse model response as JSON: {snippet!r}"
    ) from last_error


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# HTTP transport (stdlib urllib)
# --------------------------------------------------------------------------- #


def _urlopen(request: urllib.request.Request, timeout: float) -> Any:
    """Thin wrapper around :func:`urllib.request.urlopen` so tests can patch it."""

    return urllib.request.urlopen(request, timeout=timeout)


def _unreachable(base_url: str, exc: BaseException) -> ModelUnavailable:
    return ModelUnavailable(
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

    Connection-level failures raise :class:`ModelUnavailable`; HTTP 4xx/5xx and
    malformed JSON replies raise :class:`ModelError` with a body snippet.
    """

    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)

    try:
        with _urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        snippet = _body_snippet(exc)
        detail = f"HTTP {exc.code}"
        if snippet:
            detail = f"{detail}: {snippet}"
        raise ModelError(
            f"llama.cpp server at {base_url} returned {detail} "
            f"for {method} {path}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _unreachable(base_url, exc) from exc

    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = " ".join(text.split())[:300]
        raise ModelError(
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


class Extractor:
    """Calls a llama.cpp server with the window prompt and returns parsed records."""

    def __init__(self, cfg: Config, logger: logging.Logger | None, events: Any) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger("dbmaker")
        self.events = events
        self.calls = 0
        self.errors = 0

    # -- infrastructure ---------------------------------------------------

    @property
    def base_url(self) -> str:
        return str(self.cfg.llm_url or "http://127.0.0.1:8080").rstrip("/")

    def _emit(self, event: str, **fields: object) -> None:
        emit = getattr(self.events, "emit", None)
        if not callable(emit):
            return
        try:
            emit(event, **fields)
        except Exception:  # noqa: BLE001 - events must never break a run
            self.logger.debug("event %s could not be emitted", event, exc_info=True)

    def ensure_model(self) -> None:
        """Resolve ``cfg.model`` against ``/v1/models`` and fail early if unusable.

        An empty ``cfg.model`` selects the first id reported by the server and
        writes it back into ``cfg.model``; a non-empty value must be listed.
        """

        try:
            listing = _request_json(
                self.base_url,
                "GET",
                "/v1/models",
                None,
                self.cfg.request_timeout,
            )
        except ModelUnavailable:
            raise
        except ModelError as exc:
            raise ModelUnavailable(str(exc)) from exc

        available = _model_ids(listing)
        if not available:
            raise ModelUnavailable(
                f"llama.cpp server at {self.base_url} reports no model in "
                f"/v1/models; load one with: {_START_HINT}"
            )

        configured = str(self.cfg.model or "").strip()
        if not configured:
            self.cfg.model = available[0]
            self.logger.info(
                "model resolved from llama.cpp server: %s (url=%s)",
                self.cfg.model, self.base_url,
            )
        elif configured not in available:
            listed = ", ".join(available)
            raise ModelUnavailable(
                f"model {configured!r} is not served by llama.cpp at "
                f"{self.base_url}; available: {listed}"
            )
        else:
            self.cfg.model = configured
            self.logger.info(
                "llama.cpp model ready: %s (url=%s)", configured, self.base_url
            )
        self._emit("model_ready", model=self.cfg.model, url=self.base_url)

    # -- calls ------------------------------------------------------------

    def _chat(self, user_prompt: str) -> ModelReply:
        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature,
            "seed": self.cfg.seed,
            "top_p": 1.0,
            "max_tokens": self.cfg.num_predict,
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.think)},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "records",
                    "strict": True,
                    "schema": RECORDS_SCHEMA,
                },
            },
        }
        response = _request_json(
            self.base_url,
            "POST",
            "/v1/chat/completions",
            payload,
            self.cfg.request_timeout,
        )
        latency = time.perf_counter() - started

        choices = _field(response, "choices", [])
        choice = choices[0] if isinstance(choices, list) and choices else {}
        message = _field(choice, "message", {}) or {}
        content = _field(message, "content", "") or ""
        reasoning = _field(message, "reasoning_content", "") or ""
        if not isinstance(content, str):
            content = str(content)
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)

        if not _strip_thinking(content).strip():
            # Seen with --think and a small --num-predict: the model spends the
            # whole budget on reasoning and never emits the JSON answer.
            reasoning_text = reasoning.strip() or content.strip()
            if reasoning_text:
                raise ModelParseError(
                    "model returned only reasoning text (thinking) and no answer; "
                    f"--think with --num-predict {self.cfg.num_predict} is too small "
                    "for this model - raise --num-predict or use --no-think"
                )

        usage = _field(response, "usage", {}) or {}
        return ModelReply(
            records=parse_response(content),
            raw=content,
            thinking=reasoning,
            prompt_tokens=_as_int(_field(usage, "prompt_tokens")),
            eval_tokens=_as_int(_field(usage, "completion_tokens")),
            latency_s=latency,
        )

    def _run(self, user_prompt: str, kind: str, central_id: str) -> ModelReply:
        attempts = max(0, int(self.cfg.retries)) + 1
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            self.calls += 1
            try:
                reply = self._chat(user_prompt)
            except ModelParseError as exc:
                last_error = exc
                self.errors += 1
                self.logger.warning(
                    "model parse error: kind=%s block=%s attempt=%d/%d error=%s",
                    kind, central_id, attempt, attempts, exc,
                )
                self._emit(
                    "model_parse_error",
                    kind=kind,
                    block_id=central_id,
                    attempt=attempt,
                    attempts=attempts,
                    error=str(exc),
                )
                continue
            except Exception as exc:  # noqa: BLE001 - transport and API errors
                last_error = exc
                self.errors += 1
                self.logger.error(
                    "model call failed: kind=%s block=%s attempt=%d/%d error=%r",
                    kind, central_id, attempt, attempts, exc,
                )
                self._emit(
                    "model_error",
                    kind=kind,
                    block_id=central_id,
                    attempt=attempt,
                    attempts=attempts,
                    error=repr(exc),
                )
                continue

            self.logger.info(
                "model call ok: kind=%s block=%s attempt=%d records=%d latency=%.2fs",
                kind, central_id, attempt, len(reply.records), reply.latency_s,
            )
            self._emit(
                "model_call",
                kind=kind,
                block_id=central_id,
                attempt=attempt,
                attempts=attempts,
                records=len(reply.records),
                latency_s=round(reply.latency_s, 3),
                prompt_tokens=reply.prompt_tokens,
                eval_tokens=reply.eval_tokens,
                think=bool(self.cfg.think),
                raw=reply.raw.strip()[:200],
            )
            return reply

        message = (
            f"{kind} failed after {attempts} attempt(s) for block {central_id}: "
            f"{last_error}"
        )
        if isinstance(last_error, ModelUnavailable):
            raise ModelUnavailable(message) from last_error
        if isinstance(last_error, ModelParseError):
            raise ModelParseError(message) from last_error
        raise ModelError(message) from last_error

    def extract(self, window: Sequence[Block], central_id: str) -> ModelReply:
        """Extract records from the central block of ``window``."""

        user_prompt = build_user_prompt(window, central_id)
        return self._run(user_prompt, kind="extract", central_id=central_id)

    def repair(
        self,
        window: Sequence[Block],
        central_id: str,
        invalid: ModelRecord,
        issues: Sequence[str],
    ) -> ModelReply:
        """Ask the model to fix one rejected record."""

        user_prompt = build_repair_prompt(window, central_id, invalid, issues)
        reply = self._run(user_prompt, kind="repair", central_id=central_id)
        if not reply.records:
            raise ModelParseError(
                f"repair returned no records for block {central_id}"
            )
        return reply
