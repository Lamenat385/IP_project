from __future__ import annotations

import re
import time

import requests

from .config import Config
from .search import SearchResult

_SYSTEM_PROMPT = (
    "You are a strict relevance classifier for a PDF document search engine. "
    "You are given a topic and metadata of a single document. "
    "Decide whether the document is clearly relevant to the topic. "
    "Reply with exactly one word: YES or NO. Never explain and never add other words."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ModelUnavailable(RuntimeError):
    pass


class _LlamaClient:
    """Minimal client for a llama.cpp OpenAI-compatible server."""

    def __init__(self, base_url: str, timeout: float) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.timeout = timeout

    def _snippet(self, response: requests.Response, limit: int = 300) -> str:
        text = (response.text or "").strip()
        return text[:limit]

    def list_models(self) -> list[str]:
        url = f"{self.base_url}/v1/models"
        try:
            response = requests.get(url, timeout=self.timeout)
        except requests.RequestException as exc:  # noqa: PERF203
            raise ModelUnavailable(
                f"cannot reach llama.cpp server at {self.base_url}; "
                "start it with: llama-server -m <model.gguf> --port 8080"
            ) from exc
        if response.status_code >= 400:
            raise ModelUnavailable(
                f"llama.cpp server at {self.base_url} returned HTTP {response.status_code}: "
                f"{self._snippet(response)}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ModelUnavailable(
                f"llama.cpp server at {self.base_url} returned invalid JSON: "
                f"{self._snippet(response)}"
            ) from exc

        entries = None
        if isinstance(payload, dict):
            entries = payload.get("data")
            if not entries:
                entries = payload.get("models")
        if not isinstance(entries, list):
            entries = []

        ids: list[str] = []
        for entry in entries:
            value = None
            if isinstance(entry, dict):
                for key in ("id", "model", "name"):
                    candidate = entry.get(key)
                    if isinstance(candidate, str) and candidate:
                        value = candidate
                        break
            elif isinstance(entry, str) and entry:
                value = entry
            if value and value not in ids:
                ids.append(value)
        return ids

    def chat(self, payload: dict) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"cannot reach llama.cpp server at {self.base_url}; "
                "start it with: llama-server -m <model.gguf> --port 8080"
            ) from exc
        if response.status_code >= 400:
            raise RuntimeError(
                f"llama.cpp server at {self.base_url} returned HTTP {response.status_code}: "
                f"{self._snippet(response)}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"llama.cpp server at {self.base_url} returned invalid JSON: "
                f"{self._snippet(response)}"
            ) from exc

        if not isinstance(data, dict):
            return ""
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        first = choices[0]
        if not isinstance(first, dict):
            return ""
        message = first.get("message")
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if content is None:
            return ""
        return content if isinstance(content, str) else str(content)


class RelevanceChecker:
    def __init__(self, cfg: Config, logger, events) -> None:
        self.cfg = cfg
        self.logger = logger
        self.events = events
        self.client = _LlamaClient(cfg.llm_url, timeout=cfg.relevance_timeout)
        self.checked = 0
        self.relevant = 0
        self.errors = 0

    def ensure_model(self) -> None:
        available = self.client.list_models()
        if not available:
            raise ModelUnavailable(
                f"llama.cpp server at {self.cfg.llm_url} reported no models; "
                "start it with: llama-server -m <model.gguf> --port 8080"
            )

        if not self.cfg.model:
            self.cfg.model = available[0]
        elif self.cfg.model not in available:
            raise ModelUnavailable(
                f"model {self.cfg.model!r} is not available on llama.cpp server at "
                f"{self.cfg.llm_url}; available: {available}"
            )
        self.logger.info("llama.cpp model ready: %s (url=%s)", self.cfg.model, self.cfg.llm_url)

    @staticmethod
    def _strip_thinking(text: str) -> str:
        text = _THINK_RE.sub(" ", text)
        if "</think>" in text.lower():
            idx = text.lower().rfind("</think>")
            text = text[idx + len("</think>"):]
        return text

    @classmethod
    def _parse_verdict(cls, text: str) -> bool | None:
        cleaned = cls._strip_thinking(text or "").strip().lower()
        if not cleaned:
            return None
        if re.search(r"\byes\b", cleaned):
            return True
        if re.search(r"\bno\b", cleaned):
            return False
        return None

    def _ask(self, theme: str, result: SearchResult, strict: bool) -> tuple[bool | None, str]:
        if strict:
            user = (
                f"Topic: {theme}\n"
                f"Document title: {result.title}\n"
                f"Document URL: {result.url}\n"
                f"Document snippet: {result.snippet}\n\n"
                "Is this document clearly relevant to the topic? "
                "Answer with exactly one word: YES or NO."
            )
        else:
            user = (
                f"Topic: {theme}\n"
                f"Document title: {result.title}\n"
                f"Document URL: {result.url}\n"
                f"Document snippet: {result.snippet}\n\n"
                "Is this document relevant to the topic? Answer YES or NO."
            )

        payload = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "seed": 42,
            "top_p": 1.0,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        content = self.client.chat(payload)
        return self._parse_verdict(content), content

    def check(self, theme: str, result: SearchResult) -> bool:
        self.checked += 1
        attempts = max(1, self.cfg.relevance_retries)
        for attempt in range(1, attempts + 1):
            strict = attempt > 1
            started = time.perf_counter()
            try:
                verdict, raw = self._ask(theme, result, strict=strict)
            except Exception as exc:  # noqa: BLE001
                self.errors += 1
                self.logger.error(
                    "relevance model error: theme=%r url=%s attempt=%d error=%r",
                    theme, result.url, attempt, exc,
                )
                self.events.emit("relevance_error", theme=theme, url=result.url, attempt=attempt, error=repr(exc))
                continue

            latency = time.perf_counter() - started
            if verdict is not None:
                if verdict:
                    self.relevant += 1
                self.logger.info(
                    "relevance: theme=%r verdict=%s latency=%.2fs url=%s",
                    theme, "RELEVANT" if verdict else "IRRELEVANT", latency, result.url,
                )
                self.events.emit(
                    "relevance",
                    theme=theme,
                    url=result.url,
                    title=result.title,
                    verdict=verdict,
                    attempt=attempt,
                    latency_s=round(latency, 3),
                    raw=raw.strip()[:200],
                )
                return verdict

            self.logger.warning(
                "relevance unparsable: theme=%r url=%s attempt=%d raw=%r",
                theme, result.url, attempt, raw.strip()[:120],
            )
            self.events.emit(
                "relevance_unparsable",
                theme=theme,
                url=result.url,
                attempt=attempt,
                raw=raw.strip()[:200],
            )

        fallback = self.cfg.model_error_relevant
        self.logger.warning(
            "relevance fallback applied: theme=%r url=%s fallback_relevant=%s",
            theme, result.url, fallback,
        )
        self.events.emit("relevance_fallback", theme=theme, url=result.url, verdict=fallback)
        if fallback:
            self.relevant += 1
        return fallback
