"""Агентский цикл бенчмарка и три конфигурации: clean, RAG, DB.

Каждая конфигурация проходит задания в одинаковом цикле «модель → вызов
инструментов → наблюдения → финальный ответ». Отличается только набор
инструментов:

* ``clean`` — инструментов нет, модель отвечает только по условию;
* ``rag`` — инструмент ``retrieve_chunks`` (BM25 по чанкам ``cleaned.md``;
  при переданном embedder — гибрид BM25 + эмбеддинги);
* ``db`` — инструмент ``search_knowledge`` (LLM-поиск по дереву
  ``knowledge.db`` из ``module_tools``).

Бюджет контекста инструментов (по умолчанию 6000 символов) одинаков для RAG и
DB и контролируется в одном месте — :func:`fit_payload`.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .budget import fit_payload
from .db_tool import SearchKnowledgeTool
from .retrieval import Embeddings, HybridRetriever, RetrieveChunksTool
from .schema import Task

CONFIG_NAMES: tuple[str, ...] = ("clean", "rag", "db")

BASE_SYSTEM_PROMPT = (
    "Ты — ИИ-агент, решающий математические задачи по высшей математике. "
    "Приведи развёрнутое решение: обоснуй каждый шаг, запиши нужные формулы, "
    "промежуточные вычисления и в конце явно сформулируй итоговый ответ. "
    "Если задание требует проверить готовое решение — найди ошибку, объясни её "
    "и приведи исправленное решение. Если требуется описать алгоритм — перечисли "
    "шаги и примени их к указанному примеру. Если требуется дать определение или "
    "сформулировать теорему — сделай это полно и точно. Не пропускай шаги и не "
    "выдумывай факты, формулы или источники."
)

RAG_TOOL_PROMPT = (
    " У тебя есть инструмент retrieve_chunks: он ищет релевантные фрагменты "
    "очищенного корпуса учебных пособий. Прежде чем дать окончательный ответ, "
    "обязательно вызови retrieve_chunks хотя бы один раз (можно несколько раз, "
    "формулируя собственные поисковые запросы и уточняя их), чтобы опереться на "
    "материал корпуса. Собери достаточно сведений из найденных фрагментов, затем "
    "дай развёрнутый ответ. Не ссылайся на сведения, которых нет в найденных "
    "фрагментах."
)

DB_TOOL_PROMPT = (
    " У тебя есть инструмент search_knowledge: он ищет релевантные записи "
    "(факты, законы, умения) в семантическом дереве базы знаний по словесному "
    "описанию запроса. Прежде чем дать окончательный ответ, обязательно вызови "
    "search_knowledge хотя бы один раз (можно несколько раз, уточняя запрос), "
    "чтобы опереться на записи базы знаний. Опирайся на найденные записи, затем "
    "дай развёрнутый ответ. Не выдумывай записи и источники, которых нет в "
    "результатах поиска."
)


def system_prompt_for(config_name: str) -> str:
    """Вернуть системный промпт для конфигурации."""

    if config_name == "clean":
        return BASE_SYSTEM_PROMPT
    if config_name == "rag":
        return BASE_SYSTEM_PROMPT + RAG_TOOL_PROMPT
    if config_name == "db":
        return BASE_SYSTEM_PROMPT + DB_TOOL_PROMPT
    raise ValueError(f"неизвестная конфигурация: {config_name!r}")


@dataclass(frozen=True)
class RunConfig:
    """Параметры одного прогона конфигурации по заданиям."""

    name: str
    max_steps: int = 6
    max_tool_calls: int = 4
    max_context_chars: int = 6000
    max_tokens: int = 16384
    temperature: float = 0.0
    seed: int | None = 42
    require_tool_use: bool = True
    max_tool_nudges: int = 2

    def __post_init__(self) -> None:
        if self.name not in CONFIG_NAMES:
            raise ValueError(f"неизвестная конфигурация: {self.name!r}")
        if int(self.max_steps) < 1:
            raise ValueError("max_steps должен быть >= 1")
        if int(self.max_tool_calls) < 0:
            raise ValueError("max_tool_calls должен быть >= 0")
        if int(self.max_context_chars) < 0:
            raise ValueError("max_context_chars должен быть >= 0")
        if int(self.max_tokens) < 1:
            raise ValueError("max_tokens должен быть >= 1")
        if int(self.max_tool_nudges) < 0:
            raise ValueError("max_tool_nudges должен быть >= 0")


@dataclass
class Tool:
    """Протокол инструмента агента (duck typing)."""

    name: str
    schema: Callable[[], dict[str, Any]]
    call: Callable[[Mapping[str, Any]], dict[str, Any]]


def _assistant_tool_message(response: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": response.content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in response.tool_calls
        ],
    }


def run_task(
    task: Task,
    model: Any,
    tools: Sequence[Any],
    config: RunConfig,
) -> dict[str, Any]:
    """Выполнить одно задание в агентском цикле и вернуть запись результата."""

    started = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt_for(config.name)},
        {"role": "user", "content": task.prompt},
    ]
    tool_schemas = [tool.schema() for tool in tools]
    tools_by_name = {tool.name: tool for tool in tools}

    answer = ""
    model_calls = 0
    tool_call_count = 0
    context_used = 0
    tool_nudges = 0
    tool_records: list[dict[str, Any]] = []
    stopped_reason = "final"
    error: str | None = None
    final_hint_sent = False

    try:
        while model_calls < config.max_steps:
            is_last_step = model_calls == config.max_steps - 1
            budget_exhausted = (config.max_context_chars - context_used) < 2
            tool_budget_exhausted = config.max_tool_calls > 0 and tool_call_count >= config.max_tool_calls
            tools_for_call: list[dict[str, Any]] | None = tool_schemas if tool_schemas else None
            # Резервируем последний шаг под финальный ответ и принудительно
            # переводим модель в режим ответа, когда лимиты инструментов/контекста
            # исчерпаны: иначе на сложной задаче можно остаться без ответа.
            if tools and tools_for_call and (is_last_step or tool_budget_exhausted or (budget_exhausted and tool_call_count > 0)):
                tools_for_call = None
                if not final_hint_sent:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Лимит шагов или вызовов инструментов исчерпан. Сформулируй "
                                "окончательный развёрнутый ответ по уже полученным результатам, "
                                "не вызывая инструменты."
                            ),
                        }
                    )
                    final_hint_sent = True

            response = model.chat(
                messages,
                tools=tools_for_call,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                seed=config.seed,
            )
            model_calls += 1

            if response.tool_calls and tools and tools_for_call is not None:
                messages.append(_assistant_tool_message(response))
                for call in response.tool_calls:
                    if tool_call_count >= config.max_tool_calls:
                        payload: dict[str, Any] = {
                            "tool": call.name,
                            "error": "превышен лимит вызовов инструментов",
                            "items": [],
                        }
                        executed = False
                    else:
                        tool = tools_by_name.get(call.name)
                        if tool is None:
                            payload = {
                                "tool": call.name,
                                "error": f"неизвестный инструмент: {call.name}",
                                "items": [],
                            }
                            executed = False
                        else:
                            remaining = config.max_context_chars - context_used
                            if remaining < 2:
                                payload = {
                                    "tool": call.name,
                                    "error": "исчерпан бюджет контекста инструментов",
                                    "items": [],
                                }
                                executed = False
                            else:
                                try:
                                    payload = tool.call(call.arguments)
                                except Exception as exc:  # noqa: BLE001
                                    payload = {
                                        "tool": call.name,
                                        "error": f"{type(exc).__name__}: {exc}",
                                        "items": [],
                                    }
                                executed = True
                    if executed:
                        tool_call_count += 1
                    remaining = max(0, config.max_context_chars - context_used)
                    fitted, observation = fit_payload(payload, remaining)
                    if not observation and remaining >= 2:
                        observation = "{}"
                    context_used += len(observation)
                    record_error = fitted.get("error") if fitted else payload.get("error")
                    tool_records.append(
                        {
                            "name": call.name,
                            "arguments": dict(call.arguments),
                            "chars": len(observation),
                            "truncated": bool(fitted.get("truncated", False)),
                            "error": record_error,
                            "items_returned": len(fitted.get("items") or []),
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": observation,
                        }
                    )
                continue

            content = (response.content or "").strip()
            if content:
                # Для RAG/DB требуем хотя бы один реальный вызов инструмента,
                # иначе модель может проигнорировать контекст и сравнение
                # выродится в clean-режим.
                if (
                    tools
                    and tools_for_call is not None
                    and config.require_tool_use
                    and tool_call_count == 0
                    and tool_nudges < config.max_tool_nudges
                    and model_calls < config.max_steps
                ):
                    messages.append({"role": "assistant", "content": content})
                    tool_names = ", ".join(tool.name for tool in tools)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Ты ещё не вызвал ни одного инструмента. Обязательно вызови "
                                f"{tool_names} хотя бы один раз, чтобы получить сведения из "
                                "источника, и только после этого дай окончательный ответ."
                            ),
                        }
                    )
                    tool_nudges += 1
                    continue
                answer = content
                stopped_reason = "final"
                break
            stopped_reason = "max_steps" if model_calls >= config.max_steps else "empty_response"
            break

        if not answer and stopped_reason == "final":
            stopped_reason = "max_steps"
    except Exception as exc:  # noqa: BLE001 - фиксируем ошибку в результате
        error = f"{type(exc).__name__}: {exc}"
        stopped_reason = "error"

    duration = time.perf_counter() - started
    return {
        "task_id": task.id,
        "config": config.name,
        "dry_run": bool(getattr(model, "dry_run", False)),
        "model": str(getattr(model, "model_name", type(model).__name__)),
        "answer": answer,
        "tool_calls": tool_records,
        "model_calls": model_calls,
        "tool_call_count": tool_call_count,
        "tool_nudges": tool_nudges,
        "context_chars": context_used,
        "context_limit_chars": config.max_context_chars,
        "stopped_reason": stopped_reason,
        "duration_s": round(duration, 4),
        "error": error,
    }


def write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    """Записать последовательность JSON-объектов в UTF-8 JSONL."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Прочитать JSONL (пустые строки игнорируются)."""

    records: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def run_benchmark(
    tasks: Sequence[Task],
    configs: Sequence[str],
    *,
    model_factory: Callable[[str], Any],
    tools_factory: Callable[[str, Any], Sequence[Any]],
    run_configs: Mapping[str, RunConfig] | None = None,
    output_dir: str | Path | None = None,
    on_result: Callable[[str, dict[str, Any]], None] | None = None,
    workers: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Прогнать задания во всех конфигурациях и (опционально) сохранить JSONL.

    ``workers > 1`` выполняет задания конфигурации параллельно в пуле потоков
    (запросы к llama.cpp серверу уходят одновременно в разные слоты), но
    сохраняет исходный порядок результатов и вызывает ``on_result`` из
    главного потока по мере готовности.
    """

    if int(workers) < 1:
        raise ValueError("workers должен быть >= 1")
    overrides = dict(run_configs or {})
    all_results: dict[str, list[dict[str, Any]]] = {}
    for name in configs:
        if name not in CONFIG_NAMES:
            raise ValueError(f"неизвестная конфигурация: {name!r}")
        cfg = overrides.get(name, RunConfig(name=name))
        model = model_factory(name)
        tools = list(tools_factory(name, model))

        def execute(task: Task) -> dict[str, Any]:
            result = run_task(task, model, tools, cfg)
            result["task_type"] = task.type
            result["task_topic"] = task.topic
            result["task_difficulty"] = task.difficulty
            return result

        if int(workers) <= 1 or len(tasks) <= 1:
            results: list[dict[str, Any]] = []
            for task in tasks:
                result = execute(task)
                results.append(result)
                if on_result is not None:
                    on_result(name, result)
        else:
            ordered: list[dict[str, Any] | None] = [None] * len(tasks)
            max_workers = min(int(workers), len(tasks))
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f"bench-{name}") as pool:
                futures = {pool.submit(execute, task): index for index, task in enumerate(tasks)}
                for future in as_completed(futures):
                    index = futures[future]
                    result = future.result()
                    ordered[index] = result
                    if on_result is not None:
                        on_result(name, result)
            results = [item for item in ordered if item is not None]
        all_results[name] = results
        if output_dir is not None:
            write_jsonl(Path(output_dir) / f"answers_{name}.jsonl", results)
    return all_results


def build_tools_for_config(
    config_name: str,
    *,
    cleaned_path: str | Path | None = None,
    db_path: str | Path | None = None,
    llm: Any = None,
    simulated: bool = False,
    embedder: Embeddings | None = None,
    chunk_size: int = 1000,
    overlap: int = 150,
    rag_top_k: int = 5,
    hybrid_alpha: float = 0.5,
    db_limit: int = 5,
) -> list[Any]:
    """Собрать инструменты для конфигурации (clean возвращает пустой список)."""

    if config_name == "clean":
        return []
    if config_name == "rag":
        if cleaned_path is None:
            raise ValueError("для rag-конфигурации нужен cleaned_path")
        retriever = HybridRetriever.from_cleaned_markdown(
            cleaned_path,
            chunk_size=chunk_size,
            overlap=overlap,
            embedder=embedder,
            alpha=hybrid_alpha,
        )
        return [RetrieveChunksTool(retriever, default_top_k=rag_top_k, max_top_k=10)]
    if config_name == "db":
        if db_path is None:
            raise ValueError("для db-конфигурации нужен db_path")
        resolved = Path(db_path)
        if not resolved.exists():
            raise FileNotFoundError(f"файл базы знаний не найден: {resolved}")
        return [
            SearchKnowledgeTool(
                resolved,
                llm=llm,
                simulated=simulated,
                default_limit=db_limit,
                max_limit=10,
            )
        ]
    raise ValueError(f"неизвестная конфигурация: {config_name!r}")
