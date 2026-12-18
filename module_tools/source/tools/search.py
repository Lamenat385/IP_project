"""Recursive LLM-guided search over the knowledge tree.

The algorithm walks the semantic tree top-down.  At every node the model
receives the user's description of what is sought and the list of candidate
child topics, and selects the branches worth descending into.  Once records
are reachable (typically in a leaf), the model receives the description and
the candidate records and picks the relevant ones.  The walk is depth-first
and stops when ``limit`` records are collected or a budget is exhausted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .db import KnowledgeDB
from .llm import LLMError, LLMUnavailable
from .prompts import (
    RECORD_SYSTEM_PROMPT,
    SELECT_SCHEMA,
    TOPIC_SYSTEM_PROMPT,
    record_select_prompt,
    topic_select_prompt,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchConfig:
    """Limits and budgets for one recursive search."""

    limit: int = 10
    max_children: int = 3
    max_nodes: int = 40
    max_llm_calls: int = 30
    max_depth: int | None = None
    record_batch_size: int = 25
    record_text_chars: int = 600
    llm_attempts: int = 2

    def __post_init__(self) -> None:
        if int(self.limit) < 1:
            raise ValueError("limit must be >= 1")
        if int(self.max_children) < 1:
            raise ValueError("max_children must be >= 1")
        if int(self.max_nodes) < 1:
            raise ValueError("max_nodes must be >= 1")
        if int(self.max_llm_calls) < 1:
            raise ValueError("max_llm_calls must be >= 1")
        if self.max_depth is not None and int(self.max_depth) < 0:
            raise ValueError("max_depth must be >= 0 or None")
        if int(self.record_batch_size) < 1:
            raise ValueError("record_batch_size must be >= 1")
        if int(self.record_text_chars) < 1:
            raise ValueError("record_text_chars must be >= 1")
        if int(self.llm_attempts) < 1:
            raise ValueError("llm_attempts must be >= 1")


@dataclass
class SearchHit:
    """One relevant record selected by the model."""

    uid: str
    label: str
    summary: str
    text: str
    node_id: int | None
    node_title: str
    path: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "label": self.label,
            "summary": self.summary,
            "text": self.text,
            "node_id": self.node_id,
            "node_title": self.node_title,
            "path": [dict(step) for step in self.path],
        }


@dataclass
class SearchResult:
    """Result of a recursive search, including a compact decision trace."""

    query: str
    hits: list[SearchHit]
    trace: list[dict[str, Any]]
    llm_calls: int
    visited_nodes: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "hits": [hit.as_dict() for hit in self.hits],
            "trace": [dict(step) for step in self.trace],
            "llm_calls": self.llm_calls,
            "visited_nodes": self.visited_nodes,
            "reason": self.reason,
        }


class _StopSearch(Exception):
    """Internal signal: a global budget or the result limit has been reached."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _parse_selection(
    response: Any, valid_ids: set[str], max_select: int
) -> list[str] | None:
    """Validate a ``{"selected": [...]}`` answer; ``None`` means invalid shape."""

    if not isinstance(response, dict):
        return None
    raw = response.get("selected")
    if not isinstance(raw, list):
        return None
    selected: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            return None
        item = item.strip()
        if item in seen or item not in valid_ids:
            continue
        seen.add(item)
        selected.append(item)
        if len(selected) >= max_select:
            break
    return selected


class _Searcher:
    def __init__(
        self,
        db: KnowledgeDB,
        llm: Any,
        query: str,
        config: SearchConfig,
    ) -> None:
        self.db = db
        self.llm = llm
        self.query = query
        self.config = config
        self.hits: list[SearchHit] = []
        self.trace: list[dict[str, Any]] = []
        self.llm_calls = 0
        self.visited_nodes = 0
        self._seen_uids: set[str] = set()
        self._tops = db.top_nodes()

    # ------------------------------------------------------------------ entry
    def run(self) -> SearchResult:
        if not self._tops:
            return self._result("empty_tree")
        try:
            if len(self._tops) == 1:
                self._visit(self._tops[0], [])
            else:
                synthetic = {
                    "node_id": None,
                    "parent_id": None,
                    "title": "Корпус",
                    "summary": "Корень дерева знаний.",
                    "keywords": [],
                    "depth": -1,
                    "path": "",
                    "dirty": False,
                }
                self._visit(synthetic, [])
        except _StopSearch as stop:
            return self._result(stop.reason)
        return self._result("exhausted")

    def _result(self, reason: str) -> SearchResult:
        return SearchResult(
            query=self.query,
            hits=list(self.hits),
            trace=list(self.trace),
            llm_calls=self.llm_calls,
            visited_nodes=self.visited_nodes,
            reason=reason,
        )

    # ------------------------------------------------------------------- walk
    def _children(self, node: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = node["node_id"]
        if node_id is None:
            return list(self._tops)
        return self.db.children(node_id)

    def _records(self, node: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = node["node_id"]
        if node_id is None:
            return []
        return self.db.records(node_id)

    def _visit(
        self, node: dict[str, Any], ancestors: list[dict[str, Any]]
    ) -> None:
        node_id = node["node_id"]
        if self.config.max_depth is not None and int(node["depth"]) > int(
            self.config.max_depth
        ):
            return
        if node_id is not None:
            if self.visited_nodes >= self.config.max_nodes:
                raise _StopSearch("node_budget")
            self.visited_nodes += 1

        chain = [dict(step) for step in ancestors] + [
            {"node_id": node_id, "title": str(node["title"])}
        ]

        direct = self._records(node)
        if direct:
            self._select_records(node, direct, chain)

        children = self._children(node)
        if self.config.max_depth is not None:
            children = [
                child
                for child in children
                if int(child["depth"]) <= int(self.config.max_depth)
            ]
        if not children:
            return

        # Local ids keep the model from copying database identifiers.
        local_to_child = {f"C{index}": child for index, child in enumerate(children, 1)}
        candidates = [
            {
                "id": local,
                "title": child["title"],
                "summary": child["summary"],
                "keywords": child["keywords"],
                "records": self.db.subtree_count(int(child["node_id"])),
            }
            for local, child in local_to_child.items()
        ]
        prompt = topic_select_prompt(
            self.query,
            node_title=str(node["title"]),
            node_summary=str(node.get("summary") or ""),
            candidates=candidates,
            max_select=self.config.max_children,
        )
        selected, error = self._ask(
            prompt=prompt,
            system=TOPIC_SYSTEM_PROMPT,
            name="topics",
            valid_ids=set(local_to_child),
            max_select=self.config.max_children,
        )
        selected_children = [local_to_child[local] for local in selected]
        entry: dict[str, Any] = {
            "action": "topics",
            "node_id": node_id,
            "title": str(node["title"]),
            "candidates": len(candidates),
            "selected": [
                {"node_id": child["node_id"], "title": child["title"]}
                for child in selected_children
            ],
        }
        if error:
            entry["error"] = error
        self.trace.append(entry)

        for child in selected_children:
            self._visit(child, chain)

    def _select_records(
        self,
        node: dict[str, Any],
        records: list[dict[str, Any]],
        chain: list[dict[str, Any]],
    ) -> None:
        remaining = self.config.limit - len(self.hits)
        for start in range(0, len(records), self.config.record_batch_size):
            if remaining <= 0:
                raise _StopSearch("limit_reached")
            batch = records[start:start + self.config.record_batch_size]
            local_to_record = {
                f"R{index}": record for index, record in enumerate(batch, 1)
            }
            prompt = record_select_prompt(
                self.query,
                node_title=str(node["title"]),
                node_summary=str(node.get("summary") or ""),
                records=[
                    {
                        "id": local,
                        "label": record["label"],
                        "summary": record["summary"],
                        "text": record["text"],
                    }
                    for local, record in local_to_record.items()
                ],
                max_select=remaining,
                max_record_chars=self.config.record_text_chars,
            )
            selected, error = self._ask(
                prompt=prompt,
                system=RECORD_SYSTEM_PROMPT,
                name="records",
                valid_ids=set(local_to_record),
                max_select=remaining,
            )
            picked = [local_to_record[local] for local in selected]
            entry: dict[str, Any] = {
                "action": "records",
                "node_id": node["node_id"],
                "title": str(node["title"]),
                "candidates": len(batch),
                "selected": [record["uid"] for record in picked],
            }
            if error:
                entry["error"] = error
            self.trace.append(entry)
            for record in picked:
                uid = str(record["uid"])
                if uid in self._seen_uids:
                    continue
                self._seen_uids.add(uid)
                self.hits.append(
                    SearchHit(
                        uid=uid,
                        label=str(record["label"]),
                        summary=str(record["summary"]),
                        text=str(record["text"]),
                        node_id=node["node_id"],
                        node_title=str(node["title"]),
                        path=[dict(step) for step in chain],
                    )
                )
                remaining -= 1
                if remaining <= 0:
                    raise _StopSearch("limit_reached")

    # -------------------------------------------------------------------- LLM
    def _ask(
        self,
        *,
        prompt: str,
        system: str,
        name: str,
        valid_ids: set[str],
        max_select: int,
    ) -> tuple[list[str], str | None]:
        """Ask for a selection; return ``(selected_local_ids, error_or_none)``."""

        if max_select <= 0:
            return [], None
        last_error: str | None = None
        for _attempt in range(self.config.llm_attempts):
            if self.llm_calls >= self.config.max_llm_calls:
                raise _StopSearch("llm_budget")
            self.llm_calls += 1
            try:
                response = self.llm.chat_json(
                    system=system, user=prompt, schema=SELECT_SCHEMA, name=name
                )
            except LLMUnavailable:
                raise
            except LLMError as exc:
                last_error = str(exc)
                logger.warning("selection call failed: name=%s error=%s", name, exc)
                continue
            selected = _parse_selection(response, valid_ids, max_select)
            if selected is not None:
                return selected, None
            last_error = "модель вернула некорректный ответ выбора"
            logger.warning("invalid selection answer: name=%s", name)
        return [], last_error


def search_knowledge(
    db_path: Path | str,
    query: str,
    llm: Any,
    *,
    config: SearchConfig | None = None,
) -> SearchResult:
    """Run the recursive LLM search over the knowledge tree.

    ``llm`` must provide ``chat_json(*, system, user, schema, name)``; the
    :class:`~source.tools.llm.LLM` client from this package does.
    """

    q = str(query or "").strip()
    if not q:
        raise ValueError("query must be a non-empty description")
    cfg = config or SearchConfig()
    with KnowledgeDB.open(db_path) as db:
        return _Searcher(db, llm, q, cfg).run()
