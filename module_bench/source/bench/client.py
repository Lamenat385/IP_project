"""Клиент llama.cpp (OpenAI-совместимый API) и dry-run заглушка модели.

``LLMClient`` используется и как чат-модель агента (с инструментами), и как
``chat_json``-клиент для ``module_tools.search_knowledge`` (DB-конфигурация).
Реальные запросы в тестах и dry-run не выполняются.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

_THINK_OPEN = "<" + "think"
_THINK_CLOSE = "</" + "think" + ">"
_THINK_RE = re.compile(
    re.escape(_THINK_OPEN) + r"\b[^>]*>.*?" + re.escape(_THINK_CLOSE),
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class ToolCall:
    """Нормализованный вызов инструмента моделью."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssistantMessage:
    """Ответ модели: текст и/или вызовы инструментов."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


def _strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_RE.sub(" ", text)
    if _THINK_CLOSE in cleaned:
        cleaned = cleaned[cleaned.rfind(_THINK_CLOSE) + len(_THINK_CLOSE):]
    elif _THINK_OPEN.lower() in cleaned.lower():
        cleaned = re.sub(re.escape(_THINK_OPEN) + r"\b[^>]*>", " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def extract_json(content: str) -> Any:
    """Извлечь JSON из ответа модели (чистый/в fence/с текстом вокруг)."""

    if not isinstance(content, str) or not content.strip():
        raise ValueError("пустой ответ модели")
    text = _strip_thinking(content).strip()
    candidates: list[str] = [text]
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        stop = text.rfind(closer)
        if start != -1 and stop > start:
            try:
                return json.loads(text[start:stop + 1])
            except json.JSONDecodeError as exc:
                last_error = exc
    raise ValueError(f"не удалось разобрать JSON из ответа модели: {last_error}")


def _normalize_base_url(base_url: str) -> str:
    base = (base_url or "http://127.0.0.1:8080").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base


class LLMClient:
    """Минимальный клиент OpenAI-совместимого llama.cpp сервера (stdlib)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "",
        *,
        timeout: float = 180.0,
        max_tokens: int = 16384,
        temperature: float = 0.0,
        seed: int | None = 42,
        retries: int = 1,
        think: bool = False,
        api_key: str = "",
        json_mode: str | None = None,
        send_chat_template_kwargs: bool | None = None,
    ) -> None:
        self.base_url = _normalize_base_url(base_url)
        self.model = model
        self.model_name = model or "(auto)"
        self.timeout = float(timeout)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.seed = seed
        self.retries = max(0, int(retries))
        self.think = bool(think)
        self.api_key = api_key or ""
        if json_mode in (None, "auto"):
            # Внешние OpenAI-совместимые API (например Polza.ai/DeepSeek) обычно
            # поддерживают json_object, но не строгий json_schema; llama.cpp — наоборот.
            self.json_mode = "json_object" if self.api_key else "json_schema"
        elif json_mode in ("json_schema", "json_object", "none"):
            self.json_mode = json_mode
        else:
            raise ValueError(f"недопустимый json_mode: {json_mode!r}")
        if send_chat_template_kwargs is None:
            self._send_chat_template_kwargs = not bool(self.api_key)
        else:
            self._send_chat_template_kwargs = bool(send_chat_template_kwargs)
        self.calls = 0

    # ------------------------------------------------------------------ HTTP
    def _request_json(self, path: str, payload: dict[str, Any] | None = None, method: str = "POST") -> Any:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            snippet = ""
            try:
                snippet = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code} от {url}: {snippet or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"llama.cpp сервер недоступен ({url}): {exc.reason}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"некорректный JSON от сервера ({url})") from exc

    def ensure_model(self) -> str:
        if self.model:
            self.model_name = self.model
            return self.model
        payload = self._request_json("/v1/models", None, "GET")
        data = payload.get("data") if isinstance(payload, Mapping) else None
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, Mapping) and first.get("id"):
                self.model = str(first["id"])
                self.model_name = self.model
                return self.model
        raise RuntimeError("сервер не вернул ни одной модели в /v1/models")

    # ------------------------------------------------------------- chat / tools
    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        tool_choice: str | None = None,
    ) -> AssistantMessage:
        model = self.ensure_model()
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "stream": False,
        }
        if self._send_chat_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": self.think}
        chosen_seed = self.seed if seed is None else seed
        if chosen_seed is not None:
            payload["seed"] = chosen_seed
        if tools:
            payload["tools"] = list(tools)
            if tool_choice:
                payload["tool_choice"] = tool_choice

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            self.calls += 1
            self.model_name = model
            try:
                response = self._request_json("/v1/chat/completions", payload, "POST")
                choices = response.get("choices") if isinstance(response, Mapping) else None
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError("ответ сервера не содержит choices")
                message = choices[0].get("message") or {}
                content = message.get("content") or ""
                if not isinstance(content, str):
                    content = str(content)
                tool_calls: list[ToolCall] = []
                raw_calls = message.get("tool_calls") or []
                if isinstance(raw_calls, list):
                    for index, raw in enumerate(raw_calls):
                        if not isinstance(raw, Mapping):
                            continue
                        fn = raw.get("function") or {}
                        name = str(fn.get("name") or "")
                        raw_args = fn.get("arguments", {})
                        if isinstance(raw_args, str):
                            try:
                                parsed = json.loads(raw_args) if raw_args.strip() else {}
                            except json.JSONDecodeError:
                                parsed = {}
                        elif isinstance(raw_args, Mapping):
                            parsed = dict(raw_args)
                        else:
                            parsed = {}
                        call_id = str(raw.get("id") or f"call_{self.calls}_{index}")
                        tool_calls.append(ToolCall(id=call_id, name=name, arguments=parsed))
                return AssistantMessage(content=content, tool_calls=tool_calls)
            except Exception as exc:  # noqa: BLE001 - повторяем ошибки сервера/сети
                last_error = exc
                if attempt < self.retries:
                    time.sleep(0.5)
                    continue
                raise
        assert last_error is not None
        raise last_error

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        name: str = "result",
        max_tokens: int | None = None,
    ) -> Any:
        """JSON-ответ по схеме (совместимо с ``module_tools`` ``LLM.chat_json``)."""

        model = self.ensure_model()
        base_payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "stream": False,
        }
        if self._send_chat_template_kwargs:
            base_payload["chat_template_kwargs"] = {"enable_thinking": self.think}
        if self.seed is not None:
            base_payload["seed"] = self.seed

        if self.json_mode == "json_schema":
            modes = ["json_schema", "json_object", "none"]
        elif self.json_mode == "json_object":
            modes = ["json_object", "none"]
        else:
            modes = ["none"]

        last_error: Exception | None = None
        for mode in modes:
            payload = dict(base_payload)
            if mode == "json_schema":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": name, "strict": True, "schema": schema},
                }
            elif mode == "json_object":
                payload["response_format"] = {"type": "json_object"}
            for attempt in range(self.retries + 1):
                self.calls += 1
                self.model_name = model
                try:
                    response = self._request_json("/v1/chat/completions", payload, "POST")
                    choices = response.get("choices") if isinstance(response, Mapping) else None
                    if not isinstance(choices, list) or not choices:
                        raise RuntimeError("ответ сервера не содержит choices")
                    message = choices[0].get("message") or {}
                    content = message.get("content") or ""
                    return extract_json(content)
                except RuntimeError as exc:
                    last_error = exc
                    text = str(exc)
                    # Провайдер не поддержал response_format — пробуем следующий режим.
                    if mode != "none" and ("HTTP 400" in text or "HTTP 422" in text):
                        break
                    if attempt < self.retries:
                        time.sleep(0.5)
                        continue
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if attempt < self.retries:
                        time.sleep(0.5)
                        continue
                    break
        assert last_error is not None
        raise last_error


class DryRunModel:
    """Детерминированная заглушка модели для проверки конвейера без сервера.

    Если агенту доступны инструменты и среди сообщений ещё нет наблюдений
    инструментов, модель делает один вызов первого инструмента (``query`` —
    текст задания). После получения результата (или для clean-конфигурации без
    инструментов) возвращает финальный ответ-заглушку. Содержимое ответа не
    предназначено для оценки качества.
    """

    dry_run = True
    model_name = "dry-run-stub"

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        tool_choice: str | None = None,
    ) -> AssistantMessage:
        self.calls += 1
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        user_messages = [m for m in messages if m.get("role") == "user"]
        task_text = str(user_messages[-1].get("content", "")) if user_messages else ""
        if tools and not tool_messages:
            function = tools[0].get("function") or {}
            tool_name = str(function.get("name") or "")
            if tool_name == "retrieve_chunks":
                args: dict[str, Any] = {"query": task_text[:400], "top_k": 5}
            elif tool_name == "search_knowledge":
                args = {"query": task_text[:400], "limit": 5}
            else:
                args = {"query": task_text[:400]}
            return AssistantMessage(
                content="",
                tool_calls=[ToolCall(id=f"dry_call_{self.calls}", name=tool_name, arguments=args)],
            )
        if tool_messages:
            content = (
                "DRY-RUN: заглушка ответа агента после вызова инструмента. "
                "Реальный прогон на модели не выполнялся."
            )
        else:
            content = (
                "DRY-RUN: заглушка ответа чистой модели без контекста. "
                "Реальный прогон на модели не выполнялся."
            )
        return AssistantMessage(content=content, tool_calls=[])

    def chat_json(self, *, system: str, user: str, schema: dict[str, Any], name: str = "result") -> Any:  # pragma: no cover
        raise RuntimeError("DryRunModel не поддерживает реальные JSON-вызовы судьи")
