"""Command-line entrypoint for the recursive LLM search over the knowledge tree."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .db import KnowledgeDBError
from .llm import LLM, LLMUnavailable
from .search import SearchConfig, SearchResult, search_knowledge

_DEFAULT_DB = (
    Path(__file__).resolve().parents[3]
    / "module_database_maker"
    / "data"
    / "knowledge.db"
)


def _make_llm(args: argparse.Namespace) -> LLM:
    return LLM(
        base_url=args.llm_url,
        model=args.model,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )


def _format_trace(result: SearchResult) -> str:
    lines = ["Ход поиска:"]
    for step in result.trace:
        action = step.get("action")
        title = step.get("title") or ""
        if action == "topics":
            selected = ", ".join(
                f"[{item['node_id']}] {item['title']}" for item in step.get("selected", [])
            )
            lines.append(
                f"  темы  узел [{step.get('node_id')}] «{title}»: "
                f"кандидатов {step.get('candidates', 0)} -> {selected or 'ничего'}"
            )
        else:
            selected = ", ".join(step.get("selected", []))
            lines.append(
                f"  записи узел [{step.get('node_id')}] «{title}»: "
                f"кандидатов {step.get('candidates', 0)} -> "
                f"{selected or 'ничего'}"
            )
        if step.get("error"):
            lines.append(f"    ошибка: {step['error']}")
    return "\n".join(lines)


def _format_text(result: SearchResult) -> str:
    lines: list[str] = [
        f"Найдено записей: {len(result.hits)} "
        f"(вызовов LLM: {result.llm_calls}, узлов: {result.visited_nodes}, "
        f"причина остановки: {result.reason})"
    ]
    if not result.hits:
        lines.append("Ничего не найдено.")
        return "\n".join(lines)
    for index, hit in enumerate(result.hits, 1):
        path = " > ".join(str(step.get("title") or "") for step in hit.path)
        lines.append("")
        lines.append(f"[{index}] {hit.uid} ({hit.label}) — {hit.summary}")
        lines.append(f"    Путь: {path}")
        lines.append(f"    Текст: {hit.text}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="search.py",
        description=(
            "Рекурсивный поиск знаний по дереву: LLM выбирает подтемы по описанию "
            "запроса, спускается к записям и отбирает релевантные."
        ),
    )
    parser.add_argument("query", help="описание того, что нужно найти")
    parser.add_argument("--db", default=str(_DEFAULT_DB), help="файл knowledge.db")
    parser.add_argument("--limit", type=int, default=10, help="сколько записей собрать")
    parser.add_argument(
        "--max-children", type=int, default=3,
        help="сколько подтем максимум выбирает LLM на одном узле",
    )
    parser.add_argument(
        "--max-nodes", type=int, default=40, help="бюджет посещённых узлов"
    )
    parser.add_argument(
        "--max-llm-calls", type=int, default=30, help="бюджет вызовов LLM"
    )
    parser.add_argument(
        "--max-depth", type=int, default=None, help="максимальная глубина узлов (корень=0)"
    )
    parser.add_argument(
        "--record-batch-size", type=int, default=25,
        help="сколько записей узла показывать LLM за один раз",
    )
    parser.add_argument(
        "--record-text-chars", type=int, default=600,
        help="сколько символов текста записи показывать LLM",
    )
    parser.add_argument("--llm-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="", help="id модели; пусто — первая в /v1/models")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--json", dest="as_json", action="store_true", help="вывести JSON")
    parser.add_argument("--trace", action="store_true", help="показать ход поиска")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        db_path = Path(args.db)
        if not db_path.exists():
            raise FileNotFoundError(f"knowledge database not found: {db_path}")
        config = SearchConfig(
            limit=args.limit,
            max_children=args.max_children,
            max_nodes=args.max_nodes,
            max_llm_calls=args.max_llm_calls,
            max_depth=args.max_depth,
            record_batch_size=args.record_batch_size,
            record_text_chars=args.record_text_chars,
        )
        llm = _make_llm(args)
        llm.ensure_model()
        result = search_knowledge(db_path, args.query, llm, config=config)
        if args.as_json:
            print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        else:
            if args.trace:
                print(_format_trace(result))
                print()
            print(_format_text(result))
        return 0
    except KeyboardInterrupt:
        print("error: прервано пользователем", file=sys.stderr)
        return 130
    except (LLMUnavailable, KnowledgeDBError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI must not dump tracebacks
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
