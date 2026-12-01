"""Ollama client wrapper: model availability, calls, retries and parsing.

Only stdlib plus the ``ollama`` package are used (CONTRACT 2).  The package is
imported defensively: if it is missing the module still imports (so the rest of
the module, and the tests, work without it) and ``ModelUnavailable`` is raised
as soon as a call is attempted.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

try:  # pragma: no cover - depends on the environment
    from ollama import Client
except ImportError:  # pragma: no cover - ollama is a runtime dependency
    Client = None  # type: ignore[assignment,misc]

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


class ModelUnavailable(RuntimeError):
    """Ollama is unreachable or the configured model is not installed."""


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
    nested inside an earlier unclosed brace (``{"oops": ... [{"records": ...}]``)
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


class Extractor:
    """Calls Ollama with the window prompt and returns parsed records."""

    def __init__(self, cfg: Config, logger: logging.Logger | None, events: Any) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger("dbmaker")
        self.events = events
        self._client: Any = None
        self.calls = 0
        self.errors = 0

    # -- infrastructure ---------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            if Client is None:
                raise ModelUnavailable(
                    "python package 'ollama' is not installed; "
                    "run: pip install ollama"
                )
            try:
                self._client = Client(
                    host=self.cfg.ollama_host,
                    timeout=self.cfg.request_timeout,
                )
            except Exception as exc:  # noqa: BLE001
                raise ModelUnavailable(
                    f"cannot create an Ollama client for "
                    f"{self.cfg.ollama_host}: {exc!r}"
                ) from exc
        return self._client

    def _emit(self, event: str, **fields: object) -> None:
        emit = getattr(self.events, "emit", None)
        if not callable(emit):
            return
        try:
            emit(event, **fields)
        except Exception:  # noqa: BLE001 - events must never break a run
            self.logger.debug("event %s could not be emitted", event, exc_info=True)

    def ensure_model(self) -> None:
        """Fail early with a helpful message when the model is missing."""

        try:
            listing = self.client.list()
        except ModelUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(
                f"cannot reach Ollama at {self.cfg.ollama_host}: {exc!r}"
            ) from exc

        names: set[str] = set()
        models = _field(listing, "models")
        if models is None and isinstance(listing, dict):
            models = listing.get("models", [])
        for model in models or []:
            for attr in ("model", "name"):
                value = _field(model, attr)
                if value:
                    value = str(value)
                    names.add(value)
                    if ":" in value:
                        names.add(value.split(":", 1)[0])
                    else:
                        names.add(f"{value}:latest")

        if self.cfg.model not in names:
            raise ModelUnavailable(
                f"model {self.cfg.model!r} not found in Ollama; "
                f"run: ollama pull {self.cfg.model}"
            )
        self.logger.info(
            "Ollama model ready: %s (host=%s)", self.cfg.model, self.cfg.ollama_host
        )
        self._emit("model_ready", model=self.cfg.model, host=self.cfg.ollama_host)

    # -- calls ------------------------------------------------------------

    def _chat(self, user_prompt: str) -> ModelReply:
        started = time.perf_counter()
        response = self.client.chat(
            model=self.cfg.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            format=RECORDS_SCHEMA,
            think=bool(self.cfg.think),
            options={
                "temperature": self.cfg.temperature,
                "seed": self.cfg.seed,
                "num_ctx": self.cfg.num_ctx,
                "num_predict": self.cfg.num_predict,
                "top_p": 1.0,
            },
        )
        latency = time.perf_counter() - started

        message = _field(response, "message")
        content = _field(message, "content", "") or ""
        thinking = _field(message, "thinking", "") or ""
        if not isinstance(content, str):
            content = str(content)

        if not content.strip() and str(thinking).strip():
            # Seen with --think and a small --num-predict: the model spends the
            # whole budget on reasoning and never emits the JSON answer.
            raise ModelParseError(
                "model returned only reasoning text (thinking) and no answer; "
                f"--think with --num-predict {self.cfg.num_predict} is too small "
                "for this model - raise --num-predict or use --no-think"
            )

        return ModelReply(
            records=parse_response(content),
            raw=content,
            thinking=str(thinking),
            prompt_tokens=_as_int(_field(response, "prompt_eval_count")),
            eval_tokens=_as_int(_field(response, "eval_count")),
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