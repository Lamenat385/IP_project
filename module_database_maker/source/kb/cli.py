"""Command-line interface for the knowledge tree database.

Implements the commands described in ``CONTRACT.md`` section 3
(``source/kb/cli.py`` и ``kb.py``): ``build``, ``add``, ``merge`` and the
agent-facing read commands ``outline``, ``show``, ``find``, ``record``,
``path``, ``stats``, ``check``.

Only :mod:`source.kb.store`, :mod:`source.kb.llm` and
:mod:`source.kb.importer` are imported at module load time; the build and
merge modules are imported lazily inside the command handlers so the CLI
stays importable (and read commands stay usable) independently of them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .llm import LLM, LLMUnavailable
from .store import Store, StoreError

__all__ = ["build_parser", "main"]

#: Допустимые метки записей (см. ``source/kb/schema.py``).
_LABELS: tuple[str, ...] = ("факт", "закон", "умение")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _print_json(payload: Any) -> None:
    """Print ``payload`` as pretty UTF-8 JSON to stdout."""

    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _make_llm(args: argparse.Namespace) -> LLM:
    """Construct the LLM client from parsed CLI flags."""

    return LLM(
        base_url=args.llm_url,
        model=args.model,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
    )


def _print_import_line(imported: Any) -> None:
    """Print one compact line describing an :class:`ImportResult`."""

    path = getattr(imported, "path", "")
    total = getattr(imported, "records_total", 0)
    new = getattr(imported, "records_new", 0)
    dup = getattr(imported, "records_dup", 0)
    if getattr(imported, "skipped", False):
        print(
            f"Журнал {path}: пропущен (уже импортирован), записей {total}"
        )
    else:
        print(
            f"Журнал {path}: импортирован, записей {total}, "
            f"новых {new}, дублей {dup}"
        )


def _print_merge_stats(stats: Any) -> None:
    """Print a compact report for a :class:`MergeStats`-like object."""

    print(
        f"Журналов добавлено: {getattr(stats, 'journals_added', 0)}"
    )
    print(
        "Записей добавлено: "
        f"{getattr(stats, 'records_added', 0)}, "
        f"уже было: {getattr(stats, 'records_existing', 0)}, "
        f"вхождений добавлено: {getattr(stats, 'occurrences_added', 0)}"
    )
    print(
        f"Узлов добавлено: {getattr(stats, 'nodes_added', 0)}, "
        f"сопоставлено: {getattr(stats, 'nodes_matched', 0)}, "
        f"записей слито: {getattr(stats, 'records_merged', 0)}"
    )
    print(
        f"Дроблений: {getattr(stats, 'splits', 0)}, "
        f"фолбэк-дроблений: {getattr(stats, 'fallback_splits', 0)}, "
        f"обновлено сводок: {getattr(stats, 'refreshed', 0)}"
    )


def _print_build_result(result: Any) -> None:
    """Print the report of a ``build_database`` call."""

    for imported in getattr(result, "imports", ()) or ():
        _print_import_line(imported)
    tree = getattr(result, "tree", None)
    if tree is None:
        return
    print(f"Записей: {getattr(tree, 'records', 0)}, "
          f"юнитов: {getattr(tree, 'units', 0)}, "
          f"тем: {getattr(tree, 'topics', 0)}")
    print(f"Узлов добавлено: {getattr(tree, 'nodes_created', 0)}")
    print(
        f"Дроблений: {getattr(tree, 'splits', 0)}, "
        f"фолбэк-дроблений: {getattr(tree, 'fallback_splits', 0)}, "
        f"неразобранных: {getattr(tree, 'unresolved', 0)}, "
        f"обновлено сводок: {getattr(tree, 'refreshed', 0)}"
    )


def _print_add_result(stats: Any) -> None:
    """Print the report of one ``add_journal`` call."""

    imported = getattr(stats, "imported", None)
    if imported is not None:
        _print_import_line(imported)
    print(f"Ожидающих записей: {getattr(stats, 'pending', 0)}")
    merge = getattr(stats, "merge", None)
    if merge is not None:
        _print_merge_stats(merge)


# --------------------------------------------------------------------------- #
# Write commands (lazy import of build/merge)
# --------------------------------------------------------------------------- #
def _require_input_file(path: Path, what: str) -> None:
    """Raise ``FileNotFoundError`` if an input file is missing or not a file."""

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")


def _cmd_build(args: argparse.Namespace) -> int:
    from .build import build_database

    db_path = Path(args.db)
    journal_paths = [Path(journal) for journal in args.journal]
    for journal_path in journal_paths:
        _require_input_file(journal_path, "journal")
    llm = _make_llm(args)
    llm.ensure_model()
    result = build_database(
        db_path,
        journal_paths,
        llm,
        overwrite=args.overwrite,
        leaf_cap=args.leaf_cap,
        max_depth=args.max_depth,
        batch_size=args.batch_size,
    )
    _print_build_result(result)
    return 0


def _cmd_add(args: argparse.Namespace) -> int:
    from .merge import add_journal

    db_path = Path(args.db)
    _require_input_file(db_path, "database")
    journal_paths = [Path(journal) for journal in args.journal]
    for journal_path in journal_paths:
        _require_input_file(journal_path, "journal")
    llm = _make_llm(args)
    llm.ensure_model()
    for journal_path in journal_paths:
        stats = add_journal(
            db_path,
            journal_path,
            llm,
            leaf_cap=args.leaf_cap,
            max_depth=args.max_depth,
            batch_size=args.batch_size,
        )
        _print_add_result(stats)
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    from .merge import merge_databases

    a_path = Path(args.a)
    b_path = Path(args.b)
    _require_input_file(a_path, "database")
    _require_input_file(b_path, "database")
    llm = _make_llm(args)
    llm.ensure_model()
    stats = merge_databases(
        a_path,
        b_path,
        Path(args.out),
        llm,
        overwrite=args.overwrite,
        leaf_cap=args.leaf_cap,
        max_depth=args.max_depth,
        batch_size=args.batch_size,
    )
    _print_merge_stats(stats)
    return 0


# --------------------------------------------------------------------------- #
# Read commands
# --------------------------------------------------------------------------- #
def _outline_tree(store: Store, node: dict, depth: int) -> dict:
    """Build the recursive JSON outline rooted at ``node``."""

    item = dict(node)
    item["counts"] = store.subtree_count(int(node["node_id"]))
    children: list[dict] = []
    if depth > 0:
        for child in store.children(int(node["node_id"])):
            children.append(_outline_tree(store, child, depth - 1))
    return {"node": item, "children": children}


def _print_outline_text(
    store: Store, node: dict, depth: int, level: int = 0
) -> None:
    counts = store.subtree_count(int(node["node_id"]))
    indent = "  " * level
    print(
        f"{indent}[{node['node_id']}] {node['title']} — "
        f"записей {counts['total']}"
    )
    if depth > 0:
        for child in store.children(int(node["node_id"])):
            _print_outline_text(store, child, depth - 1, level + 1)


def _cmd_outline(args: argparse.Namespace) -> int:
    if args.depth < 0:
        raise ValueError("--depth не может быть отрицательным")
    with Store.open(Path(args.db), readonly=True) as store:
        if args.node is not None:
            node = store.get_node(args.node)
            if node is None:
                raise ValueError(f"узел не найден: {args.node}")
        else:
            top = store.top_nodes()
            if not top:
                if args.as_json:
                    _print_json({"node": None, "children": []})
                else:
                    print("дерево пусто")
                return 0
            node = top[0]
        if args.as_json:
            _print_json(_outline_tree(store, node, args.depth))
        else:
            _print_outline_text(store, node, args.depth)
    return 0


def _print_show_text(
    node: dict,
    children: list[dict],
    records: list[dict],
    direct_count: int,
) -> None:
    print(f"[{node['node_id']}] {node['title']}")
    if node.get("path"):
        print(f"Путь: {node['path']}")
    summary = node.get("summary") or "—"
    print(f"Сводка: {summary}")
    keywords = node.get("keywords") or []
    print(f"Ключевые слова: {', '.join(keywords) if keywords else '—'}")
    counts = node.get("counts") or {}
    print(
        f"Записей в поддереве: {counts.get('total', 0)} "
        f"(факт {counts.get('факт', 0)}, "
        f"закон {counts.get('закон', 0)}, "
        f"умение {counts.get('умение', 0)})"
    )
    print(f"Прямых записей: {direct_count}")
    print("Дети:")
    if children:
        for child in children:
            child_total = (child.get("counts") or {}).get("total", 0)
            print(
                f"  [{child['node_id']}] {child['title']} — "
                f"записей {child_total}"
            )
    else:
        print("  —")
    print("Записи:")
    if records:
        for record in records:
            print(
                f"  [{record['label']}] {record['uid']} — "
                f"{record.get('summary', '')}"
            )
        if direct_count > len(records):
            print(f"  … показано {len(records)} из {direct_count}")
    else:
        print("  —")


def _cmd_show(args: argparse.Namespace) -> int:
    if args.limit < 0:
        raise ValueError("--limit не может быть отрицательным")
    with Store.open(Path(args.db), readonly=True) as store:
        node = store.get_node(args.node)
        if node is None:
            raise ValueError(f"узел не найден: {args.node}")
        node_id = int(node["node_id"])
        all_records = store.node_records(node_id)
        direct_count = len(all_records)
        records = [
            {
                "uid": record["uid"],
                "label": record["label"],
                "summary": record["summary"],
            }
            for record in all_records[: args.limit]
        ]
        children = []
        for child in store.children(node_id):
            children.append(
                {
                    "node_id": child["node_id"],
                    "title": child["title"],
                    "summary": child["summary"],
                    "depth": child["depth"],
                    "counts": store.subtree_count(int(child["node_id"])),
                }
            )
        node_obj = dict(node)
        node_obj["counts"] = store.subtree_count(node_id)
        node_obj["direct_records"] = direct_count
        if args.as_json:
            _print_json(
                {"node": node_obj, "children": children, "records": records}
            )
        else:
            _print_show_text(node_obj, children, records, direct_count)
    return 0


def _print_find_text(nodes: list[dict], records: list[dict]) -> None:
    print("Узлы:")
    if nodes:
        for node in nodes:
            line = f"  [{node['node_id']}] {node['title']}"
            path = node.get("path") or ""
            if path:
                line += f" (путь {path})"
            summary = node.get("summary") or ""
            if summary:
                line += f" — {summary}"
            print(line)
    else:
        print("  —")
    print("Записи:")
    if records:
        for record in records:
            print(
                f"  [{record['label']}] {record['uid']} — "
                f"{record.get('summary', '')}"
            )
    else:
        print("  —")


def _cmd_find(args: argparse.Namespace) -> int:
    if args.limit < 0:
        raise ValueError("--limit не может быть отрицательным")
    with Store.open(Path(args.db), readonly=True) as store:
        if args.label is not None:
            # Label filtering happens after FTS ranking, so fetch a larger
            # candidate pool before filtering and slicing to --limit.
            pool_limit = max(args.limit * 5, 50)
            candidates = store.find_nodes(args.query, limit=pool_limit)
            nodes = [
                node
                for node in candidates
                if store.labels_count(int(node["node_id"])).get(
                    args.label, 0
                )
                > 0
            ][: args.limit]
            records = store.find_records(
                args.query, limit=args.limit, label=args.label
            )
        else:
            nodes = store.find_nodes(args.query, limit=args.limit)
            records = store.find_records(args.query, limit=args.limit)
        if args.as_json:
            _print_json({"nodes": nodes, "records": records})
        else:
            _print_find_text(nodes, records)
    return 0


def _print_record_text(
    record: dict,
    node: dict | None,
    occurrences: list[dict],
    path: list[dict],
) -> None:
    print(f"UID: {record['uid']}")
    print(f"Метка: {record['label']}")
    print(f"Сводка: {record['summary']}")
    print(f"Текст: {record['text']}")
    if node is not None:
        print(f"Узел: [{node['node_id']}] {node['title']}")
    else:
        print("Узел: —")
    if path:
        print(
            "Путь: "
            + " / ".join(
                f"[{item['node_id']}] {item['title']}" for item in path
            )
        )
    else:
        print("Путь: —")
    print("Источник:")
    if occurrences:
        for occurrence in occurrences:
            parts: list[str] = []
            if occurrence.get("doc"):
                parts.append(f"документ: {occurrence['doc']}")
            if occurrence.get("block_id"):
                parts.append(f"блок: {occurrence['block_id']}")
            heading = occurrence.get("heading_path") or []
            if heading:
                parts.append("заголовки: " + " > ".join(heading))
            parts.append(
                f"символы {occurrence.get('char_start', 0)}–"
                f"{occurrence.get('char_end', 0)}"
            )
            parts.append(
                f"строки {occurrence.get('line_start', 0)}–"
                f"{occurrence.get('line_end', 0)}"
            )
            parts.append(
                f"журнал {occurrence.get('journal_id')}, "
                f"id {occurrence.get('source_id')}"
            )
            print("  " + ", ".join(parts))
    else:
        print("  —")


def _cmd_record(args: argparse.Namespace) -> int:
    with Store.open(Path(args.db), readonly=True) as store:
        record = store.record(args.uid)
        if record is None:
            raise ValueError(f"запись не найдена: {args.uid}")
        node = store.record_node(args.uid)
        occurrences = store.occurrences(args.uid)
        path: list[dict] = []
        if node is not None:
            path = [
                {"node_id": item["node_id"], "title": item["title"]}
                for item in store.path_nodes(int(node["node_id"]))
            ]
        if args.as_json:
            _print_json(
                {
                    "record": record,
                    "node": node,
                    "occurrences": occurrences,
                    "path": path,
                }
            )
        else:
            _print_record_text(record, node, occurrences, path)
    return 0


def _cmd_path(args: argparse.Namespace) -> int:
    with Store.open(Path(args.db), readonly=True) as store:
        record = store.record(args.uid)
        if record is None:
            raise ValueError(f"запись не найдена: {args.uid}")
        node = store.record_node(args.uid)
        if node is None:
            raise ValueError(
                f"запись не привязана к дереву: {args.uid}"
            )
        chain = store.path_nodes(int(node["node_id"]))
        path = [
            {"node_id": item["node_id"], "title": item["title"]}
            for item in chain
        ]
        if args.as_json:
            _print_json({"uid": args.uid, "path": path})
        else:
            print("Путь:")
            for item in path:
                print(f"  [{item['node_id']}] {item['title']}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with Store.open(Path(args.db), readonly=True) as store:
        overview = store.overview()
    if args.as_json:
        _print_json(overview)
    else:
        labels = overview.get("labels", {}) or {}
        print(f"Записей: {overview.get('records', 0)}")
        print(f"Вхождений: {overview.get('occurrences', 0)}")
        print(f"Журналов: {overview.get('journals', 0)}")
        print(
            f"Узлов: {overview.get('nodes', 0)} "
            f"(листьев: {overview.get('leaves', 0)})"
        )
        print(f"Макс. глубина: {overview.get('max_depth', 0)}")
        print(f"Без узла: {overview.get('unplaced', 0)}")
        print(
            "Метки: "
            + ", ".join(f"{label} {count}" for label, count in labels.items())
        )
        print(f"Корень: {overview.get('root_id')}")
        print(f"Схема: {overview.get('schema_version')}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    with Store.open(Path(args.db), readonly=True) as store:
        issues = store.check()
    if not issues:
        print("ok")
        return 0
    for issue in issues:
        print(issue)
    return 1


# --------------------------------------------------------------------------- #
# Argument parser
# --------------------------------------------------------------------------- #
def _add_llm_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm-url",
        default="http://127.0.0.1:8080",
        help="адрес llama.cpp сервера (default: http://127.0.0.1:8080)",
    )
    parser.add_argument("--model", default="", help="id модели (default: пусто)")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--leaf-cap", type=int, default=20)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=60)


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="вывести JSON",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argparse parser with all subcommands."""

    parser = argparse.ArgumentParser(
        prog="kb.py",
        description="Семантическое дерево знаний: сборка, слияние и чтение.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="построить БД из журналов")
    p_build.add_argument(
        "--journal", nargs="+", required=True, metavar="J",
        help="один или несколько JSONL-журналов",
    )
    p_build.add_argument("--db", required=True, metavar="D")
    p_build.add_argument("--overwrite", action="store_true")
    _add_llm_flags(p_build)
    p_build.set_defaults(handler=_cmd_build)

    p_add = sub.add_parser("add", help="добавить журналы в существующую БД")
    p_add.add_argument("--db", required=True, metavar="D")
    p_add.add_argument(
        "--journal", nargs="+", required=True, metavar="J",
        help="один или несколько JSONL-журналов",
    )
    _add_llm_flags(p_add)
    p_add.set_defaults(handler=_cmd_add)

    p_merge = sub.add_parser("merge", help="слить две БД в одну")
    p_merge.add_argument("--a", required=True, metavar="A")
    p_merge.add_argument("--b", required=True, metavar="B")
    p_merge.add_argument("--out", required=True, metavar="C")
    p_merge.add_argument("--overwrite", action="store_true")
    _add_llm_flags(p_merge)
    p_merge.set_defaults(handler=_cmd_merge)

    p_outline = sub.add_parser("outline", help="показать структуру дерева")
    p_outline.add_argument("--db", required=True, metavar="D")
    p_outline.add_argument("--node", type=int, default=None, metavar="N")
    p_outline.add_argument("--depth", type=int, default=2)
    _add_json_flag(p_outline)
    p_outline.set_defaults(handler=_cmd_outline)

    p_show = sub.add_parser("show", help="показать узел, детей и записи")
    p_show.add_argument("--db", required=True, metavar="D")
    p_show.add_argument("node", type=int, metavar="NODE")
    p_show.add_argument("--limit", type=int, default=50)
    _add_json_flag(p_show)
    p_show.set_defaults(handler=_cmd_show)

    p_find = sub.add_parser("find", help="полнотекстовый поиск по дереву")
    p_find.add_argument("--db", required=True, metavar="D")
    p_find.add_argument("query", metavar="QUERY")
    p_find.add_argument("--limit", type=int, default=10)
    p_find.add_argument("--label", choices=_LABELS, default=None)
    _add_json_flag(p_find)
    p_find.set_defaults(handler=_cmd_find)

    p_record = sub.add_parser("record", help="показать запись по uid")
    p_record.add_argument("--db", required=True, metavar="D")
    p_record.add_argument("uid", metavar="UID")
    _add_json_flag(p_record)
    p_record.set_defaults(handler=_cmd_record)

    p_path = sub.add_parser("path", help="путь к узлу записи")
    p_path.add_argument("--db", required=True, metavar="D")
    p_path.add_argument("uid", metavar="UID")
    _add_json_flag(p_path)
    p_path.set_defaults(handler=_cmd_path)

    p_stats = sub.add_parser("stats", help="статистика БД")
    p_stats.add_argument("--db", required=True, metavar="D")
    _add_json_flag(p_stats)
    p_stats.set_defaults(handler=_cmd_stats)

    p_check = sub.add_parser("check", help="проверить инварианты БД")
    p_check.add_argument("--db", required=True, metavar="D")
    p_check.set_defaults(handler=_cmd_check)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return the process exit code (0/1/2/130)."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args) or 0)
    except KeyboardInterrupt:
        print("error: прервано пользователем", file=sys.stderr)
        return 130
    except (LLMUnavailable, StoreError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI must not dump tracebacks
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
