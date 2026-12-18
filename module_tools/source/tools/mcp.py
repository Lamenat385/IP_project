"""Minimal MCP (Model Context Protocol) server over stdio.

The server speaks newline-delimited JSON-RPC 2.0 on stdin/stdout and exposes
one tool, ``search_knowledge`` (the recursive LLM search over the knowledge
tree).  No third-party SDK is needed: the transport is standard library only,
so the module keeps its stdlib-only runtime.

Supported methods: ``initialize``, ``ping``, ``tools/list``, ``tools/call``,
``logging/setLevel``; notifications (messages without ``id``) are accepted and
never answered.
"""

from __future__ import annotations

import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any, TextIO

from .db import KnowledgeDBError
from .llm import LLMError, LLMUnavailable
from .search import SearchConfig, search_knowledge

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "module-tools-search"
SERVER_VERSION = "0.1.0"
TOOL_NAME = "search_knowledge"

_INSTRUCTIONS = (
    "Инструмент search_knowledge ищет знания в семантическом дереве учебников: "
    "передайте словесное описание того, что нужно найти, и получите релевантные "
    "записи (факт/закон/умение) с полным текстом, меткой и путём по дереву."
)

_TOOL_DESCRIPTION = (
    "Рекурсивный поиск знаний по дереву. Модель последовательно выбирает "
    "подтемы по описанию запроса и затем отбирает релевантные записи в "
    "найденных разделах. Возвращает JSON: query, hits (uid, label, summary, "
    "text, node_id, node_title, path), trace, llm_calls, visited_nodes, reason. "
    "Подходит для вопросов вроде «как умножить две матрицы» или «правила де "
    "Моргана»; возвращает только действительно найденные записи."
)

_TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {
            "type": "string",
            "minLength": 1,
            "description": "Словесное описание того, что нужно найти.",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "default": 10,
            "description": "Сколько записей собрать.",
        },
        "max_children": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "default": 3,
            "description": "Сколько подтем максимум выбирает модель на одном узле.",
        },
        "max_nodes": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "default": 40,
            "description": "Бюджет посещённых узлов дерева.",
        },
        "max_llm_calls": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "default": 30,
            "description": "Бюджет вызовов LLM.",
        },
        "max_depth": {
            "type": "integer",
            "minimum": 0,
            "maximum": 50,
            "description": "Максимальная глубина узлов (корень = 0); если не задана — без ограничения.",
        },
        "record_batch_size": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "default": 25,
            "description": "Сколько записей узла показывать модели за один вызов.",
        },
        "record_text_chars": {
            "type": "integer",
            "minimum": 50,
            "maximum": 2000,
            "default": 600,
            "description": "Сколько символов текста записи показывать модели.",
        },
    },
}

_TOOL_SPEC: dict[str, Any] = {
    "name": TOOL_NAME,
    "title": "Поиск по дереву знаний",
    "description": _TOOL_DESCRIPTION,
    "inputSchema": _TOOL_INPUT_SCHEMA,
    "annotations": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
}

#: Integer arguments: ``name -> (minimum, maximum, default)``.
_INT_ARGS: dict[str, tuple[int, int, int]] = {
    "limit": (1, 50, 10),
    "max_children": (1, 10, 3),
    "max_nodes": (1, 200, 40),
    "max_llm_calls": (1, 100, 30),
    "record_batch_size": (1, 50, 25),
    "record_text_chars": (50, 2000, 600),
}
_DEPTH_MIN, _DEPTH_MAX = 0, 50


class _InvalidParams(Exception):
    """Raised for invalid JSON-RPC params (maps to ``-32602``)."""


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": int(code), "message": message},
    }


def _result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _validate_arguments(arguments: Any) -> tuple[str, SearchConfig]:
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise _InvalidParams("arguments must be an object")

    allowed = set(_TOOL_INPUT_SCHEMA["properties"])
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise _InvalidParams(f"Unknown argument(s): {', '.join(unknown)}")

    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise _InvalidParams("argument 'query' must be a non-empty string")

    values: dict[str, Any] = {}
    for name, (minimum, maximum, default) in _INT_ARGS.items():
        if name in arguments:
            value = arguments[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise _InvalidParams(f"argument '{name}' must be an integer")
            if value < minimum or value > maximum:
                raise _InvalidParams(
                    f"argument '{name}' must be between {minimum} and {maximum}"
                )
            values[name] = value
        else:
            values[name] = default

    if "max_depth" in arguments and arguments["max_depth"] is not None:
        depth = arguments["max_depth"]
        if isinstance(depth, bool) or not isinstance(depth, int):
            raise _InvalidParams("argument 'max_depth' must be an integer")
        if depth < _DEPTH_MIN or depth > _DEPTH_MAX:
            raise _InvalidParams(
                f"argument 'max_depth' must be between {_DEPTH_MIN} and {_DEPTH_MAX}"
            )
        values["max_depth"] = depth
    else:
        values["max_depth"] = None

    return query.strip(), SearchConfig(**values)


class MCPSearchServer:
    """JSON-RPC/MCP dispatcher around :func:`search_knowledge`."""

    def __init__(
        self,
        db_path: Path | str,
        llm: Any,
        *,
        server_name: str = SERVER_NAME,
        server_version: str = SERVER_VERSION,
    ) -> None:
        self.db_path = Path(db_path)
        self.llm = llm
        self.server_name = server_name
        self.server_version = server_version

    # ------------------------------------------------------------- transport
    def handle_raw(self, line: str) -> dict[str, Any] | None:
        """Parse one line and return the response, or ``None`` for notifications."""

        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            return _error(None, -32700, f"Parse error: {exc}")
        return self.handle_message(message)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid Request")
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _error(message.get("id"), -32600, "Invalid Request: missing method")

        # Notifications (no id) are accepted silently.
        if "id" not in message:
            return None

        request_id = message.get("id")
        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error(request_id, -32602, "Invalid params: params must be an object")

        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [copy.deepcopy(_TOOL_SPEC)]}
            elif method == "tools/call":
                result = self._tools_call(params)
            elif method == "logging/setLevel":
                result = {}
            else:
                return _error(request_id, -32601, f"Method not found: {method}")
        except _InvalidParams as exc:
            return _error(request_id, -32602, str(exc))
        except Exception as exc:  # noqa: BLE001 - server must not die on one message
            logger.exception("unexpected MCP handler error for %s", method)
            return _error(request_id, -32603, f"Internal error: {exc}")
        return _result(request_id, result)

    # --------------------------------------------------------------- methods
    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        version = (
            requested.strip()
            if isinstance(requested, str) and requested.strip()
            else PROTOCOL_VERSION
        )
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {
                "name": self.server_name,
                "title": "Knowledge Tree Search",
                "version": self.server_version,
            },
            "instructions": _INSTRUCTIONS,
        }

    def _tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise _InvalidParams("tools/call requires a string 'name'")
        if name != TOOL_NAME:
            raise _InvalidParams(f"Unknown tool: {name}")
        query, config = _validate_arguments(params.get("arguments", {}))

        try:
            if not self.db_path.exists():
                raise KnowledgeDBError(f"database not found: {self.db_path}")
            ensure_model = getattr(self.llm, "ensure_model", None)
            if callable(ensure_model):
                ensure_model()
            outcome = search_knowledge(self.db_path, query, self.llm, config=config)
        except (KnowledgeDBError, LLMUnavailable, LLMError, FileNotFoundError, ValueError) as exc:
            return {
                "content": [{"type": "text", "text": f"error: {exc}"}],
                "isError": True,
            }
        except Exception as exc:  # noqa: BLE001 - tool failures become isError results
            logger.exception("search_knowledge failed")
            return {
                "content": [{"type": "text", "text": f"error: {type(exc).__name__}: {exc}"}],
                "isError": True,
            }

        payload = outcome.as_dict()
        return {
            "content": [
                {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
            ],
            "isError": False,
        }


def serve_stdio(
    server: MCPSearchServer,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Read newline-delimited JSON-RPC from ``stdin`` and answer on ``stdout``."""

    source = stdin if stdin is not None else sys.stdin
    sink = stdout if stdout is not None else sys.stdout
    # MCP stdio is UTF-8; on Windows redirected streams otherwise use the ANSI
    # codepage, which corrupts Russian queries and replies.
    for stream, kwargs in ((source, {"encoding": "utf-8"}), (sink, {"encoding": "utf-8", "newline": "\n"})):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(**kwargs)
            except (ValueError, OSError):
                pass

    for raw in source:
        line = raw.strip()
        if not line:
            continue
        response = server.handle_raw(line)
        if response is None:
            continue
        sink.write(json.dumps(response, ensure_ascii=False) + "\n")
        sink.flush()
    return 0
