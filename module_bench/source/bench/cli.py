"""CLI бенчмарка: validate / stats / run / judge / report / pipeline.

По умолчанию пути к очищенному корпусу и БД указывают на единое рабочее
пространство проекта (``workspace/cleaned/cleaned.md`` и
``workspace/databases/knowledge.db``). Реальные прогоны на модели требуют
флаг ``--dry-run`` только для заглушек: без него CLI обращается к llama.cpp
серверу. Для проверки конвейера без сервера используйте ``--dry-run``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .client import DryRunModel, LLMClient
from .judge import DryRunJudge, judge_answers
from .progress import ProgressTracker
from .report import build_report, write_report
from .retrieval import HttpEmbeddings
from .runner import (
    CONFIG_NAMES,
    RunConfig,
    build_tools_for_config,
    read_jsonl,
    run_benchmark,
    write_jsonl,
)
from .schema import (
    DatasetError,
    filter_tasks,
    dataset_stats,
    load_tasks,
)

BENCH_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_DIR.parent
DEFAULT_TASKS = BENCH_DIR / "data" / "tasks.jsonl"
DEFAULT_CLEANED = REPO_ROOT / "workspace" / "cleaned" / "cleaned.md"
DEFAULT_DB = REPO_ROOT / "workspace" / "databases" / "knowledge.db"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _default_run_dir(dry_run: bool) -> Path:
    suffix = "dryrun" if dry_run else "live"
    return BENCH_DIR / "runs" / f"{_timestamp()}_{suffix}"


def _add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS, help="JSONL-файл заданий")


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    _add_dataset_args(parser)
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=CONFIG_NAMES,
        default=list(CONFIG_NAMES),
        help="Какие конфигурации запускать (по умолчанию все три)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Заглушки модели/инструментов без вызова llama.cpp")
    parser.add_argument("--out-dir", type=Path, default=None, help="Каталог результатов (по умолчанию module_bench/runs/...)")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число заданий (для дымового прогона)")
    parser.add_argument("--ids", nargs="+", default=None, help="Запустить только указанные id заданий")
    parser.add_argument("--topics", nargs="+", default=None, help="Фильтр по темам")
    parser.add_argument("--types", nargs="+", default=None, help="Фильтр по типам заданий")
    parser.add_argument("--difficulties", nargs="+", default=None, help="Фильтр по сложности")
    parser.add_argument("--cleaned", type=Path, default=DEFAULT_CLEANED, help="Очищенный корпус cleaned.md (для RAG)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="База знаний knowledge.db (для DB)")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8080", help="URL llama.cpp сервера")
    parser.add_argument("--model", default="", help="id модели (пусто — первая из /v1/models)")
    parser.add_argument("--judge-model", default="", help="Отдельный id модели судьи для pipeline (переопределяет --model)")
    parser.add_argument("--judge-url", default="", help="URL OpenAI-совместимого API судьи (по умолчанию --llm-url)")
    parser.add_argument(
        "--judge-api-key-env",
        default="",
        help="Имя переменной окружения с API-ключом судьи (рекомендуется вместо --judge-api-key)",
    )
    parser.add_argument("--judge-api-key", default="", help="API-ключ судьи напрямую (не рекомендуется: попадёт в историю команд)")
    parser.add_argument(
        "--judge-json-mode",
        choices=["auto", "json_schema", "json_object", "none"],
        default="auto",
        help="Режим JSON-ответа судьи: auto = json_object при API-ключе, иначе json_schema",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Число параллельных заданий/оценок (запросы к серверу идут в разные слоты; 1 = последовательно)",
    )
    parser.add_argument("--max-steps", type=int, default=6, help="Максимум вызовов модели на задание")
    parser.add_argument("--max-tool-calls", type=int, default=4, help="Максимум вызовов инструментов на задание")
    parser.add_argument(
        "--allow-tool-skip",
        action="store_true",
        help="Разрешить RAG/DB отвечать без единого вызова инструмента (по умолчанию harness требует хотя бы один вызов)",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=6000,
        help="Единый бюджет символов на наблюдения инструментов (RAG и DB)",
    )
    parser.add_argument("--max-tokens", type=int, default=16384, help="Максимум токенов ответа агента (по умолчанию 16384)")
    parser.add_argument("--judge-max-tokens", type=int, default=16384, help="Максимум токенов ответа LLM-судьи (по умолчанию 16384)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Температура генерации")
    parser.add_argument("--seed", type=int, default=42, help="Seed генерации")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Размер чанка cleaned.md для RAG")
    parser.add_argument("--overlap", type=int, default=150, help="Перекрытие чанков cleaned.md")
    parser.add_argument("--rag-top-k", type=int, default=5, help="top_k по умолчанию для retrieve_chunks")
    parser.add_argument("--db-limit", type=int, default=5, help="limit по умолчанию для search_knowledge")
    parser.add_argument(
        "--rag-mode",
        choices=["auto", "bm25", "embeddings", "hybrid"],
        default="auto",
        help="Режим RAG: auto = embeddings, если заданы --embeddings-url и --embedding-model, иначе bm25; embeddings — только косинус эмбеддингов; hybrid — BM25+эмбеддинги",
    )
    parser.add_argument(
        "--embeddings-url",
        default="",
        help="Базовый URL OpenAI-совместимого API эмбеддингов, включая /v1 (например https://polza.ai/api/v1)",
    )
    parser.add_argument("--embedding-model", default="", help="id embedding-модели (например qwen/qwen3-embedding-4b)")
    parser.add_argument(
        "--embeddings-api-key-env",
        default="",
        help="Имя переменной окружения с API-ключом эмбеддингов (рекомендуется вместо --embeddings-api-key)",
    )
    parser.add_argument("--embeddings-api-key", default="", help="API-ключ эмбеддингов напрямую (не рекомендуется)")
    parser.add_argument("--embedding-batch-size", type=int, default=16, help="Размер батча текстов для запроса эмбеддингов")
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=BENCH_DIR / "cache" / "embeddings",
        help="Каталог или JSON-файл кэша эмбеддингов",
    )
    parser.add_argument("--hybrid-alpha", type=float, default=0.5, help="Вес BM25 в hybrid-режиме (0 — только эмбеддинги, 1 — только BM25)")


def _select_tasks(args: argparse.Namespace) -> list[Any]:
    try:
        tasks = load_tasks(args.tasks)
    except DatasetError as exc:
        raise SystemExit(f"Ошибка датасета: {exc}") from exc
    selected = filter_tasks(
        tasks,
        ids=args.ids,
        topics=args.topics,
        types=args.types,
        difficulties=args.difficulties,
        limit=args.limit,
    )
    if not selected:
        raise SystemExit("После фильтрации не осталось заданий")
    return selected


def _embeddings_api_key_from_args(args: argparse.Namespace) -> str:
    direct = str(getattr(args, "embeddings_api_key", "") or "")
    if direct:
        return direct
    env_name = str(getattr(args, "embeddings_api_key_env", "") or "")
    if env_name:
        value = os.environ.get(env_name, "")
        if not value:
            raise ValueError(f"переменная окружения {env_name} не задана или пуста")
        return value
    return ""


def _resolve_rag_mode(args: argparse.Namespace) -> str:
    mode = str(getattr(args, "rag_mode", "auto") or "auto")
    url = str(getattr(args, "embeddings_url", "") or "").strip()
    model = str(getattr(args, "embedding_model", "") or "").strip()
    if mode == "auto":
        if bool(url) != bool(model):
            raise ValueError(
                "Для RAG на эмбеддингах нужно указать и --embeddings-url, и --embedding-model "
                "(либо не указывать ни один из них для BM25)"
            )
        return "embeddings" if url and model else "bm25"
    if mode in ("embeddings", "hybrid") and (not url or not model):
        raise ValueError(f"Режим --rag-mode {mode} требует --embeddings-url и --embedding-model")
    return mode


def _build_runtime(
    args: argparse.Namespace,
    config_name: str,
) -> tuple[Callable[[str], Any], Callable[[str, Any], Sequence[Any]]]:
    dry_run = bool(getattr(args, "dry_run", False))
    embedder = None
    rag_alpha = 0.5
    if config_name == "rag":
        rag_mode = _resolve_rag_mode(args)
        if rag_mode in ("embeddings", "hybrid"):
            if dry_run:
                raise ValueError(
                    "dry-run не поддерживает RAG на эмбеддингах (сетевые вызовы отключены); "
                    "запустите без --dry-run или используйте --rag-mode bm25"
                )
            embedder = HttpEmbeddings(
                base_url=args.embeddings_url,
                model=args.embedding_model,
                api_key=_embeddings_api_key_from_args(args),
                timeout=120.0,
                batch_size=args.embedding_batch_size,
                cache_path=args.embedding_cache,
            )
            rag_alpha = 0.0 if rag_mode == "embeddings" else float(args.hybrid_alpha)

    def model_factory(name: str) -> Any:
        if dry_run:
            return DryRunModel()
        return LLMClient(
            base_url=args.llm_url,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )

    def tools_factory(name: str, model: Any) -> Sequence[Any]:
        if name == "clean":
            return []
        if name == "rag":
            return build_tools_for_config(
                "rag",
                cleaned_path=args.cleaned,
                embedder=embedder,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                rag_top_k=args.rag_top_k,
                hybrid_alpha=rag_alpha,
            )
        if name == "db":
            return build_tools_for_config(
                "db",
                db_path=args.db,
                llm=model,
                simulated=dry_run,
                db_limit=args.db_limit,
            )
        raise ValueError(f"неизвестная конфигурация: {name}")

    return model_factory, tools_factory


def _run_configs(args: argparse.Namespace, selected: list[Any], out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    dry_run = bool(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_configs = {
        name: RunConfig(
            name=name,
            max_steps=args.max_steps,
            max_tool_calls=args.max_tool_calls,
            max_context_chars=args.max_context_chars,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            require_tool_use=not bool(getattr(args, "allow_tool_skip", False)),
        )
        for name in args.configs
    }
    all_results: dict[str, list[dict[str, Any]]] = {}
    total_steps = len(selected) * len(args.configs)
    tracker = ProgressTracker(out_dir, "run", total_steps)
    tracker.start()
    config_done = {name: 0 for name in args.configs}

    def on_result(name: str, record: dict[str, Any]) -> None:
        config_done[name] = config_done.get(name, 0) + 1
        status = "ok"
        if record.get("error"):
            status = "error"
        elif record.get("stopped_reason") not in (None, "final"):
            status = str(record.get("stopped_reason"))
        elif not str(record.get("answer", "")).strip():
            status = "empty"
        tracker.update(
            config=name,
            config_done=config_done[name],
            config_total=len(selected),
            task_id=str(record.get("task_id", "")),
            status=status,
            duration_s=float(record.get("duration_s", 0.0) or 0.0),
        )

    for name in args.configs:
        model_factory, tools_factory = _build_runtime(args, name)
        # model_factory/tools_factory уже привязаны к config через замыкание,
        # но run_benchmark вызывает их с именем конфигурации; передаём одно имя.
        result = run_benchmark(
            selected,
            [name],
            model_factory=model_factory,
            tools_factory=tools_factory,
            run_configs={name: run_configs[name]},
            output_dir=out_dir,
            on_result=on_result,
            workers=int(getattr(args, "workers", 1)),
        )
        all_results.update(result)
    tracker.finish()
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "configs": list(args.configs),
        "tasks_total": len(selected),
        "task_ids": [task.id for task in selected],
        "model": "dry-run-stub" if dry_run else (args.model or "(auto from /v1/models)"),
        "llm_url": args.llm_url,
        "cleaned": str(args.cleaned),
        "db": str(args.db),
        "params": {
            "workers": int(getattr(args, "workers", 1)),
            "max_steps": args.max_steps,
            "max_tool_calls": args.max_tool_calls,
            "require_tool_use": not bool(getattr(args, "allow_tool_skip", False)),
            "max_context_chars": args.max_context_chars,
            "max_tokens": args.max_tokens,
            "judge_max_tokens": getattr(args, "judge_max_tokens", 16384),
            "temperature": args.temperature,
            "seed": args.seed,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "rag_top_k": args.rag_top_k,
            "rag_mode": getattr(args, "rag_mode", "auto"),
            "effective_rag_mode": (_resolve_rag_mode(args) if "rag" in args.configs else None),
            "db_limit": args.db_limit,
            "embeddings_url": getattr(args, "embeddings_url", ""),
            "embedding_model": getattr(args, "embedding_model", ""),
            "embedding_batch_size": getattr(args, "embedding_batch_size", 16),
            "embedding_cache": str(getattr(args, "embedding_cache", "")),
            "hybrid_alpha": getattr(args, "hybrid_alpha", 0.5),
        },
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return all_results


def _detect_configs(run_dir: Path, requested: Sequence[str] | None) -> list[str]:
    if requested:
        return list(requested)
    found = []
    for name in CONFIG_NAMES:
        if (run_dir / f"answers_{name}.jsonl").exists():
            found.append(name)
    if not found:
        raise SystemExit(f"В каталоге {run_dir} не найдено answers_<config>.jsonl")
    return found


def _load_answers(run_dir: Path, configs: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    answers: dict[str, list[dict[str, Any]]] = {}
    for name in configs:
        path = run_dir / f"answers_{name}.jsonl"
        if not path.exists():
            raise SystemExit(f"Не найден файл ответов: {path}")
        answers[name] = read_jsonl(path)
    return answers


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        tasks = load_tasks(args.tasks)
    except DatasetError as exc:
        print(f"Ошибка датасета: {exc}", file=sys.stderr)
        return 2
    errors = []
    for index, task in enumerate(tasks, 1):
        if not task.prompt.strip() or not task.reference.strip() or not task.answer.strip():
            errors.append(f"задание {task.id}: пустое условие/эталон/ответ")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2
    print(f"ok: {len(tasks)} заданий, схема валидна")
    print(json.dumps(dataset_stats(tasks), ensure_ascii=False, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    try:
        tasks = load_tasks(args.tasks)
    except DatasetError as exc:
        print(f"Ошибка датасета: {exc}", file=sys.stderr)
        return 2
    stats = dataset_stats(tasks)
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0
    print(f"Всего заданий: {stats['total']}")
    print("По типам:", ", ".join(f"{k}={v}" for k, v in sorted(stats["types"].items())))
    print("По сложности:", ", ".join(f"{k}={v}" for k, v in sorted(stats["difficulties"].items())))
    print("По темам:", ", ".join(f"{k}={v}" for k, v in sorted(stats["topics"].items())))
    print("По происхождению:", ", ".join(f"{k}={v}" for k, v in sorted(stats["origins"].items())))
    print("По документам:", ", ".join(f"{k}={v}" for k, v in sorted(stats["documents"].items())))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if int(getattr(args, "workers", 1)) < 1:
        raise ValueError("--workers должен быть >= 1")
    selected = _select_tasks(args)
    out_dir = args.out_dir or _default_run_dir(bool(args.dry_run))
    results = _run_configs(args, selected, out_dir)
    print(f"{'DRY-RUN' if args.dry_run else 'RUN'}: обработано заданий: {len(selected)}")
    for name, records in results.items():
        print(f"  {name}: {len(records)} ответов -> {out_dir / f'answers_{name}.jsonl'}")
    print(f"Метаданные: {out_dir / 'run_meta.json'}")
    return 0


def _judge_api_key_from_args(args: argparse.Namespace) -> str:
    direct = str(getattr(args, "judge_api_key", "") or "")
    if direct:
        return direct
    env_name = str(getattr(args, "judge_api_key_env", "") or "")
    if env_name:
        value = os.environ.get(env_name, "")
        if not value:
            raise ValueError(f"переменная окружения {env_name} не задана или пуста")
        return value
    return ""


def _judge_model_from_args(args: argparse.Namespace) -> Any:
    if args.dry_run:
        return DryRunJudge()
    key = _judge_api_key_from_args(args)
    json_mode = getattr(args, "judge_json_mode", "auto")
    return LLMClient(
        base_url=getattr(args, "judge_url", "") or args.llm_url,
        model=args.judge_model or args.model,
        max_tokens=getattr(args, "judge_max_tokens", None) or args.max_tokens,
        temperature=0.0,
        seed=args.seed,
        api_key=key,
        json_mode=None if json_mode == "auto" else json_mode,
    )


def _add_judge_args(parser: argparse.ArgumentParser) -> None:
    _add_dataset_args(parser)
    parser.add_argument("--run-dir", type=Path, required=True, help="Каталог прогона с answers_<config>.jsonl")
    parser.add_argument("--configs", nargs="+", choices=CONFIG_NAMES, default=None, help="Конфигурации (по умолчанию — найденные файлы)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Куда сохранить judgments_<config>.jsonl (по умолчанию run-dir)")
    parser.add_argument("--dry-run", action="store_true", help="Заглушка судьи без вызова llama.cpp")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8080", help="URL llama.cpp сервера агента")
    parser.add_argument("--model", default="", help="id модели судьи (пусто — /v1/models)")
    parser.add_argument("--judge-model", default="", help="Отдельный id модели судьи (переопределяет --model)")
    parser.add_argument("--judge-url", default="", help="URL OpenAI-совместимого API судьи (например https://polza.ai/api/v1)")
    parser.add_argument(
        "--judge-api-key-env",
        default="",
        help="Имя переменной окружения с API-ключом судьи (рекомендуется вместо --judge-api-key)",
    )
    parser.add_argument("--judge-api-key", default="", help="API-ключ судьи напрямую (не рекомендуется: попадёт в историю команд)")
    parser.add_argument(
        "--judge-json-mode",
        choices=["auto", "json_schema", "json_object", "none"],
        default="auto",
        help="Режим JSON-ответа судьи: auto = json_object при API-ключе, иначе json_schema",
    )
    parser.add_argument("--max-tokens", type=int, default=16384, help="Максимум токенов судьи")
    parser.add_argument("--judge-max-tokens", type=int, default=16384, help="Максимум токенов судьи (приоритетнее --max-tokens)")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Число параллельных оценок судьи (1 = последовательно)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed судьи")


def _judge_with_progress(
    tasks: Sequence[Any],
    answers: dict[str, list[dict[str, Any]]],
    judge_model: Any,
    out_dir: Path,
    *,
    workers: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    total = sum(len(records) for records in answers.values())
    tracker = ProgressTracker(out_dir, "judge", total)
    tracker.start()
    config_done = {name: 0 for name in answers}

    def on_result(name: str, judgment: dict[str, Any]) -> None:
        config_done[name] = config_done.get(name, 0) + 1
        status = str(judgment.get("verdict") or "?")
        if judgment.get("judge_error"):
            status = "judge_error"
        tracker.update(
            config=name,
            config_done=config_done[name],
            config_total=len(answers[name]),
            task_id=str(judgment.get("task_id", "")),
            status=status,
        )

    judgments = judge_answers(
        tasks,
        answers,
        judge_model,
        output_dir=out_dir,
        on_result=on_result,
        workers=int(workers),
    )
    tracker.finish()
    return judgments


def cmd_judge(args: argparse.Namespace) -> int:
    if int(getattr(args, "workers", 1)) < 1:
        raise ValueError("--workers должен быть >= 1")
    try:
        tasks = load_tasks(args.tasks)
    except DatasetError as exc:
        print(f"Ошибка датасета: {exc}", file=sys.stderr)
        return 2
    configs = _detect_configs(args.run_dir, args.configs)
    answers = _load_answers(args.run_dir, configs)
    out_dir = args.out_dir or args.run_dir
    judge_model = _judge_model_from_args(args)
    judgments = _judge_with_progress(
        tasks,
        answers,
        judge_model,
        out_dir,
        workers=int(getattr(args, "workers", 1)),
    )
    print(f"{'DRY-RUN' if args.dry_run else 'JUDGE'}: оценено конфигураций: {len(judgments)}")
    for name, records in judgments.items():
        print(f"  {name}: {len(records)} оценок -> {out_dir / f'judgments_{name}.jsonl'}")
    return 0


def _add_report_args(parser: argparse.ArgumentParser) -> None:
    _add_dataset_args(parser)
    parser.add_argument("--run-dir", type=Path, required=True, help="Каталог прогона с answers/judgments")
    parser.add_argument("--configs", nargs="+", choices=CONFIG_NAMES, default=None, help="Конфигурации (по умолчанию — найденные)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Куда сохранить report.json/report.md (по умолчанию run-dir)")


def cmd_report(args: argparse.Namespace) -> int:
    try:
        tasks = load_tasks(args.tasks)
    except DatasetError as exc:
        print(f"Ошибка датасета: {exc}", file=sys.stderr)
        return 2
    configs = _detect_configs(args.run_dir, args.configs)
    answers = _load_answers(args.run_dir, configs)
    judgments: dict[str, list[dict[str, Any]]] = {}
    for name in configs:
        path = args.run_dir / f"judgments_{name}.jsonl"
        if not path.exists():
            raise SystemExit(f"Не найден файл оценок: {path} (сначала выполните judge)")
        judgments[name] = read_jsonl(path)
    report = build_report(tasks, answers, judgments)
    out_dir = args.out_dir or args.run_dir
    json_path, md_path = write_report(report, out_dir)
    print(f"Отчёт: {json_path}")
    print(f"Markdown: {md_path}")
    return 0


def _add_pipeline_args(parser: argparse.ArgumentParser) -> None:
    _add_run_args(parser)


def cmd_pipeline(args: argparse.Namespace) -> int:
    if int(getattr(args, "workers", 1)) < 1:
        raise ValueError("--workers должен быть >= 1")
    selected = _select_tasks(args)
    out_dir = args.out_dir or _default_run_dir(bool(args.dry_run))
    answers = _run_configs(args, selected, out_dir)
    judge_model = _judge_model_from_args(args)
    judgments = _judge_with_progress(
        selected,
        answers,
        judge_model,
        out_dir,
        workers=int(getattr(args, "workers", 1)),
    )
    report = build_report(selected, answers, judgments)
    json_path, md_path = write_report(report, out_dir)
    print(f"{'DRY-RUN' if args.dry_run else 'LIVE'} pipeline завершён: заданий {len(selected)}")
    print(f"  ответы/оценки/отчёт: {out_dir}")
    print(f"  report.json: {json_path}")
    print(f"  report.md:   {md_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench.py",
        description="Бенчмарк: 75 заданий, сравнение clean / классический RAG / семантическая БД (knowledge.db).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="Проверить датасет заданий")
    _add_dataset_args(p_validate)
    p_validate.set_defaults(func=cmd_validate)

    p_stats = sub.add_parser("stats", help="Показать статистику датасета")
    _add_dataset_args(p_stats)
    p_stats.add_argument("--json", action="store_true", help="Вывод в JSON")
    p_stats.set_defaults(func=cmd_stats)

    p_run = sub.add_parser("run", help="Запустить конфигурации по заданиям")
    _add_run_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_judge = sub.add_parser("judge", help="Оценить ответы LLM-судьёй")
    _add_judge_args(p_judge)
    p_judge.set_defaults(func=cmd_judge)

    p_report = sub.add_parser("report", help="Собрать отчёт по ответам и оценкам")
    _add_report_args(p_report)
    p_report.set_defaults(func=cmd_report)

    p_pipe = sub.add_parser("pipeline", help="run + judge + report одной командой")
    _add_pipeline_args(p_pipe)
    p_pipe.set_defaults(func=cmd_pipeline)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Прервано пользователем", file=sys.stderr)
        return 130
