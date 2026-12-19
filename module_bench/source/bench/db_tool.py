"""Инструмент агента ``search_knowledge`` для доступа к семантической БД.

В реальном прогоне DB-конфигурация вызывает
``module_tools.source.tools.search_knowledge`` (рекурсивный LLM-поиск по
дереву ``knowledge.db``). В dry-run (без обращения к модели) используется
детерминированная имитация через FTS5 по ``records_fts`` — она нужна только
для проверки конвейера и помечается в результате ``"simulated": true``.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
_QUERY_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")

SearchFn = Callable[[str, str, Any, Any], Any]


def fts_query_expression(query: str) -> str:
    """Построить безопасное FTS5-выражение (OR префиксов слов)."""

    words: list[str] = []
    seen: set[str] = set()
    for word in _QUERY_TOKEN_RE.findall(query or ""):
        normalized = word.lower().replace("ё", "е")
        if len(normalized) < 2 or normalized in seen:
            continue
        seen.add(normalized)
        words.append(word)
    return " OR ".join(f'"{word}"*' for word in words)


def _import_module_tools() -> tuple[Any, Any, Any]:
    """Лениво импортировать ``search_knowledge``/``SearchConfig`` из module_tools."""

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from module_tools.source.tools import SearchConfig, search_knowledge  # type: ignore
    except Exception:  # pragma: no cover - запасной путь, если нет namespace-пакета
        tools_source = str(REPO_ROOT / "module_tools" / "source")
        if tools_source not in sys.path:
            sys.path.insert(0, tools_source)
        import importlib

        tools_pkg = importlib.import_module("tools")
        SearchConfig = tools_pkg.SearchConfig
        search_knowledge = tools_pkg.search_knowledge
    return SearchConfig, search_knowledge, None


def _normalize_hits(raw_hits: list[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for hit in raw_hits:
        if isinstance(hit, Mapping):
            data = dict(hit)
        elif hasattr(hit, "as_dict"):
            data = hit.as_dict()
        else:
            data = {
                "uid": getattr(hit, "uid", ""),
                "label": getattr(hit, "label", ""),
                "summary": getattr(hit, "summary", ""),
                "text": getattr(hit, "text", ""),
                "node_title": getattr(hit, "node_title", ""),
                "path": getattr(hit, "path", []),
            }
        path_value = data.get("path") or []
        path_titles: list[str] = []
        for step in path_value:
            if isinstance(step, Mapping):
                title = step.get("title")
                if title:
                    path_titles.append(str(title))
            elif step:
                path_titles.append(str(step))
        items.append(
            {
                "uid": str(data.get("uid", "")),
                "label": str(data.get("label", "")),
                "summary": str(data.get("summary", "")),
                "text": str(data.get("text", "")),
                "doc": data.get("doc"),
                "node_title": str(data.get("node_title", "")),
                "path": path_titles,
            }
        )
    return items


class SearchKnowledgeTool:
    """Инструмент агента для поиска записей в семантическом дереве знаний."""

    name = "search_knowledge"
    description = (
        "Найти релевантные записи (факт / закон / умение) в семантическом дереве "
        "базы знаний по словесному описанию запроса. Инструмент сам обходит дерево "
        "и возвращает записи с меткой, сводкой, полным текстом и путём от корня."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Словесное описание того, что нужно найти в базе знаний.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
                "description": "Сколько записей вернуть (1–10).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        db_path: str | Path,
        *,
        llm: Any = None,
        simulated: bool = False,
        default_limit: int = 5,
        max_limit: int = 10,
        search_fn: SearchFn | None = None,
        search_config: Any = None,
        max_children: int = 3,
        max_nodes: int = 30,
        max_llm_calls: int = 24,
    ) -> None:
        if default_limit < 1 or max_limit < 1:
            raise ValueError("limit должен быть >= 1")
        self.db_path = Path(db_path)
        self.llm = llm
        self.simulated = bool(simulated)
        self.default_limit = min(int(default_limit), int(max_limit))
        self.max_limit = int(max_limit)
        self._search_fn = search_fn
        self._search_config = search_config
        self._max_children = int(max_children)
        self._max_nodes = int(max_nodes)
        self._max_llm_calls = int(max_llm_calls)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def _search_simulated(self, query: str, limit: int) -> dict[str, Any]:
        if not self.db_path.exists():
            return {
                "tool": self.name,
                "query": query,
                "mode": "simulated_fts",
                "simulated": True,
                "error": f"файл БД не найден: {self.db_path}",
                "items": [],
            }
        expression = fts_query_expression(query)
        if not expression:
            return {
                "tool": self.name,
                "query": query,
                "mode": "simulated_fts",
                "simulated": True,
                "items": [],
                "total_found": 0,
                "limit": limit,
                "reason": "empty_query",
            }
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            sql = """
                SELECT r.uid, r.label, r.summary, r.text,
                       (SELECT n.title FROM node_records nr
                          JOIN nodes n ON n.node_id = nr.node_id
                         WHERE nr.uid = r.uid LIMIT 1) AS node_title
                  FROM records_fts
                  JOIN records r ON r.uid = records_fts.uid
                 WHERE records_fts MATCH ?
                 ORDER BY bm25(records_fts)
                 LIMIT ?
            """
            rows = conn.execute(sql, (expression, limit)).fetchall()
            if not rows:
                like = f"%{query.strip()[:120]}%"
                rows = conn.execute(
                    """
                    SELECT uid, label, summary, text, NULL
                      FROM records
                     WHERE summary LIKE ? OR text LIKE ?
                     LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
        finally:
            conn.close()
        items = [
            {
                "uid": str(uid),
                "label": str(label),
                "summary": str(summary),
                "text": str(text),
                "doc": None,
                "node_title": str(node_title or ""),
                "path": [],
            }
            for uid, label, summary, text, node_title in rows
        ]
        return {
            "tool": self.name,
            "query": query,
            "mode": "simulated_fts",
            "simulated": True,
            "items": items,
            "total_found": len(items),
            "limit": limit,
            "reason": "simulated_limit_reached" if items else "simulated_exhausted",
        }

    def _search_real(self, query: str, limit: int) -> dict[str, Any]:
        if self._search_fn is not None:
            search_knowledge = self._search_fn
            config = self._search_config
        else:
            if self.llm is None:
                raise RuntimeError(
                    "search_knowledge требует llm с методом chat_json (либо включите simulated=True для dry-run)"
                )
            SearchConfig, search_knowledge, _ = _import_module_tools()
            config = self._search_config
            if config is None:
                config = SearchConfig(
                    limit=limit,
                    max_children=self._max_children,
                    max_nodes=self._max_nodes,
                    max_llm_calls=self._max_llm_calls,
                    record_text_chars=600,
                )
        # В module_tools.search_knowledge параметр config — keyword-only.
        result = search_knowledge(self.db_path, query, self.llm, config=config)
        if hasattr(result, "as_dict"):
            data = result.as_dict()
        elif isinstance(result, Mapping):
            data = dict(result)
        else:
            data = {"hits": getattr(result, "hits", [])}
        hits = data.get("hits") or data.get("items") or []
        items = _normalize_hits(list(hits))
        return {
            "tool": self.name,
            "query": query,
            "mode": "search_knowledge",
            "simulated": False,
            "items": items,
            "total_found": len(items),
            "limit": limit,
            "llm_calls": data.get("llm_calls"),
            "visited_nodes": data.get("visited_nodes"),
            "reason": data.get("reason"),
        }

    def call(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return {
                "tool": self.name,
                "error": "параметр query обязателен и должен быть непустой строкой",
                "items": [],
            }
        raw_limit = arguments.get("limit", self.default_limit)
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError):
            limit = self.default_limit
        limit = max(1, min(self.max_limit, limit))
        query = query.strip()
        try:
            if self.simulated:
                return self._search_simulated(query, limit)
            return self._search_real(query, limit)
        except Exception as exc:  # инструмент возвращает ошибку модели, а не роняет прогон
            return {
                "tool": self.name,
                "query": query,
                "simulated": self.simulated,
                "error": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
