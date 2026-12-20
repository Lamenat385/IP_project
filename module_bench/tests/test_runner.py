from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from source.bench.client import AssistantMessage, DryRunModel, ToolCall
from source.bench.runner import (
    RunConfig,
    build_tools_for_config,
    read_jsonl,
    run_benchmark,
    run_task,
    system_prompt_for,
)
from source.bench.schema import Task, filter_tasks, load_tasks


def _task(index: int = 1) -> Task:
    return Task(
        id=f"T{index:03d}",
        type="calculation",
        topic="sets",
        topic_ru="Множества и числовые множества",
        difficulty="easy",
        origin="new",
        documents=("0002",),
        sections=("1.1. Множества",),
        kb_topics=("Операции над множествами",),
        prompt="Найдите A ∪ B для A = {1}, B = {2}.",
        reference="A ∪ B = {1, 2}.",
        answer="{1, 2}",
        key_points=("Ответ {1, 2}",),
    )


class RecordingTool:
    name = "retrieve_chunks"

    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.items = items or [
            {"chunk_id": f"c{i}", "doc": "0002", "section": "1.1", "score": 1.0, "text": "x" * 120}
            for i in range(1, 21)
        ]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "test tool",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            },
        }

    def call(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(arguments))
        return {
            "tool": self.name,
            "query": arguments.get("query", ""),
            "items": self.items,
            "total_found": len(self.items),
        }


class ScriptedModel:
    """Модель-сценарий: последовательность ответов или реакция на сообщения."""

    model_name = "scripted"

    def __init__(self, responses: Sequence[AssistantMessage]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, tools=None, *, temperature=None, max_tokens=None, seed=None, tool_choice=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        if self.responses:
            return self.responses.pop(0)
        return AssistantMessage(content="готово")


class ToolThenFinalModel:
    model_name = "tool-then-final"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, tools=None, *, temperature=None, max_tokens=None, seed=None, tool_choice=None):
        self.calls += 1
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if tools and not tool_messages:
            return AssistantMessage(
                content="",
                tool_calls=[ToolCall(id="call_1", name=tools[0]["function"]["name"], arguments={"query": "эллипс"})],
            )
        return AssistantMessage(content="Развёрнутое решение: A ∪ B = {1, 2}.")


def test_system_prompts_describe_tools() -> None:
    assert "retrieve_chunks" not in system_prompt_for("clean")
    assert "retrieve_chunks" in system_prompt_for("rag")
    assert "search_knowledge" in system_prompt_for("db")


def test_run_task_agent_loop_tool_budget_and_context_limit() -> None:
    task = _task()
    model = ToolThenFinalModel()
    tool = RecordingTool()
    config = RunConfig(name="rag", max_context_chars=600, max_steps=4, max_tool_calls=2)
    result = run_task(task, model, [tool], config)

    assert result["answer"] == "Развёрнутое решение: A ∪ B = {1, 2}."
    assert result["config"] == "rag"
    assert result["model_calls"] == 2
    assert result["tool_call_count"] == 1
    assert result["context_chars"] <= 600
    assert result["context_chars"] > 0
    assert result["stopped_reason"] == "final"
    assert result["error"] is None
    assert result["tool_calls"][0]["name"] == "retrieve_chunks"
    assert result["tool_calls"][0]["truncated"] is True
    assert len(tool.calls) == 1
    assert model.calls == 2


def test_clean_config_passes_no_tools_and_no_context() -> None:
    task = _task()
    model = ScriptedModel([AssistantMessage(content="Ответ: {1, 2}")])
    result = run_task(task, model, [], RunConfig(name="clean"))
    assert result["answer"] == "Ответ: {1, 2}"
    assert result["tool_call_count"] == 0
    assert result["context_chars"] == 0
    assert result["model_calls"] == 1
    assert model.calls[0]["tools"] is None


def test_tool_call_limit_is_reported_to_model() -> None:
    task = _task()
    model = ScriptedModel(
        [
            AssistantMessage(tool_calls=[ToolCall(id="c1", name="retrieve_chunks", arguments={"query": "a"})]),
            AssistantMessage(content="Итог без инструмента"),
        ]
    )
    tool = RecordingTool()
    result = run_task(
        task,
        model,
        [tool],
        RunConfig(name="rag", max_tool_calls=0, max_steps=3, require_tool_use=False),
    )
    assert result["tool_call_count"] == 0
    assert result["tool_calls"][0]["error"] == "превышен лимит вызовов инструментов"
    assert result["answer"] == "Итог без инструмента"
    assert tool.calls == []


def test_unknown_tool_and_context_exhaustion_handled() -> None:
    task = _task()
    model = ScriptedModel(
        [
            AssistantMessage(tool_calls=[ToolCall(id="c1", name="unknown_tool", arguments={})]),
            AssistantMessage(content="Финальный ответ"),
        ]
    )
    result = run_task(
        task,
        model,
        [RecordingTool()],
        RunConfig(name="rag", max_steps=3, require_tool_use=False),
    )
    assert result["tool_calls"][0]["error"] == "неизвестный инструмент: unknown_tool"
    assert result["answer"] == "Финальный ответ"

    model2 = ScriptedModel(
        [
            AssistantMessage(tool_calls=[ToolCall(id="c1", name="retrieve_chunks", arguments={"query": "a"})]),
            AssistantMessage(content="После исчерпания бюджета"),
        ]
    )
    result2 = run_task(
        task,
        model2,
        [RecordingTool()],
        RunConfig(name="rag", max_context_chars=0, max_steps=3, require_tool_use=False),
    )
    assert result2["context_chars"] == 0
    assert result2["tool_calls"][0]["error"] == "исчерпан бюджет контекста инструментов"
    assert result2["answer"] == "После исчерпания бюджета"


def test_require_tool_use_nudges_model_before_final_answer() -> None:
    task = _task()
    model = ScriptedModel(
        [
            AssistantMessage(content="Ранний ответ без инструмента"),
            AssistantMessage(tool_calls=[ToolCall(id="c1", name="retrieve_chunks", arguments={"query": "эллипс"})]),
            AssistantMessage(content="Итог после инструмента"),
        ]
    )
    tool = RecordingTool()
    result = run_task(task, model, [tool], RunConfig(name="rag", max_steps=4, require_tool_use=True))
    assert result["tool_nudges"] == 1
    assert result["tool_call_count"] == 1
    assert len(tool.calls) == 1
    assert result["answer"] == "Итог после инструмента"
    assert result["model_calls"] == 3
    # Напоминание действительно отправлено модели.
    second_call_messages = model.calls[1]["messages"]
    assert any(
        m.get("role") == "user" and "ещё не вызвал ни одного инструмента" in str(m.get("content", ""))
        for m in second_call_messages
    )


def test_final_answer_is_forced_when_tool_budget_exhausted() -> None:
    task = _task()

    class OneToolThenFinalModel:
        model_name = "one-tool-then-final"

        def __init__(self) -> None:
            self.tools_seen: list[Any] = []

        def chat(self, messages, tools=None, **kwargs):
            self.tools_seen.append(tools)
            if tools:
                return AssistantMessage(
                    tool_calls=[ToolCall(id="c1", name="retrieve_chunks", arguments={"query": "эллипс"})]
                )
            return AssistantMessage(content="Финальный ответ после исчерпания лимита инструментов")

    model = OneToolThenFinalModel()
    result = run_task(
        task,
        model,
        [RecordingTool()],
        RunConfig(name="rag", max_steps=4, max_tool_calls=1, require_tool_use=False),
    )
    assert result["tool_call_count"] == 1
    assert result["answer"] == "Финальный ответ после исчерпания лимита инструментов"
    assert result["stopped_reason"] == "final"
    assert result["model_calls"] == 2
    assert model.tools_seen[0] is not None
    assert model.tools_seen[1] is None  # на финальном шаге инструменты отключены


def test_max_steps_and_model_error_are_recorded() -> None:
    task = _task()

    class AlwaysToolModel:
        model_name = "always-tool"

        def chat(self, messages, tools=None, **kwargs):
            return AssistantMessage(tool_calls=[ToolCall(id="c", name="retrieve_chunks", arguments={"query": "q"})])

    result = run_task(task, AlwaysToolModel(), [RecordingTool()], RunConfig(name="rag", max_steps=2, max_tool_calls=10))
    assert result["model_calls"] == 2
    assert result["answer"] == ""
    assert result["stopped_reason"] == "max_steps"
    assert result["error"] is None

    class BrokenModel:
        model_name = "broken"

        def chat(self, messages, tools=None, **kwargs):
            raise RuntimeError("сервер недоступен")

    broken = run_task(task, BrokenModel(), [], RunConfig(name="clean"))
    assert broken["stopped_reason"] == "error"
    assert "сервер недоступен" in (broken["error"] or "")
    assert broken["answer"] == ""


def test_dry_run_benchmark_three_configs(tmp_path: Path, sample_cleaned: Path, sample_db: Path) -> None:
    tasks = filter_tasks(load_tasks(Path(__file__).resolve().parents[1] / "data" / "tasks.jsonl"), ids=["B001", "B062", "B071"])
    assert len(tasks) == 3
    out_dir = tmp_path / "run"

    def model_factory(name: str) -> Any:
        return DryRunModel()

    def tools_factory(name: str, model: Any) -> Sequence[Any]:
        if name == "clean":
            return []
        if name == "rag":
            return build_tools_for_config("rag", cleaned_path=sample_cleaned, rag_top_k=2)
        return build_tools_for_config("db", db_path=sample_db, llm=model, simulated=True, db_limit=2)

    results = run_benchmark(
        tasks,
        ["clean", "rag", "db"],
        model_factory=model_factory,
        tools_factory=tools_factory,
        output_dir=out_dir,
    )
    assert set(results) == {"clean", "rag", "db"}
    for name, records in results.items():
        assert len(records) == 3
        path = out_dir / f"answers_{name}.jsonl"
        assert path.exists()
        assert len(read_jsonl(path)) == 3
        assert all(record["config"] == name and record["dry_run"] is True for record in records)
        assert all(record["answer"].startswith("DRY-RUN") for record in records)
        assert all(record["context_chars"] <= 6000 for record in records)

    assert all(record["tool_call_count"] == 0 for record in results["clean"])
    assert all(record["tool_call_count"] == 1 for record in results["rag"] + results["db"])
    assert all(record["tool_calls"][0]["name"] == "retrieve_chunks" for record in results["rag"])
    assert all(record["tool_calls"][0]["name"] == "search_knowledge" for record in results["db"])
    # Для DB-заглушки инструмент отдаёт лишь те записи, что совпали с FTS-запросом;
    # проверяем, что контекст не пуст хотя бы на одном задании.
    assert any(record["context_chars"] > 0 for record in results["db"])


def test_parallel_run_benchmark_preserves_order_and_runs_concurrently(tmp_path: Path) -> None:
    class SlowModel:
        model_name = "slow"

        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0
            self.calls = 0

        def chat(self, messages, tools=None, **kwargs):
            with self.lock:
                self.active += 1
                self.calls += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.05)
            with self.lock:
                self.active -= 1
            return AssistantMessage(content="Ответ готов")

    tasks = [_task(index) for index in range(1, 5)]
    model = SlowModel()
    seen: list[str] = []
    results = run_benchmark(
        tasks,
        ["clean"],
        model_factory=lambda name: model,
        tools_factory=lambda name, m: [],
        output_dir=tmp_path,
        on_result=lambda name, record: seen.append(record["task_id"]),
        workers=4,
    )
    assert [record["task_id"] for record in results["clean"]] == ["T001", "T002", "T003", "T004"]
    assert sorted(seen) == ["T001", "T002", "T003", "T004"]
    assert model.calls == 4
    assert model.max_active >= 2
    assert len(read_jsonl(tmp_path / "answers_clean.jsonl")) == 4
    try:
        run_benchmark(
            tasks,
            ["clean"],
            model_factory=lambda name: model,
            tools_factory=lambda name, m: [],
            workers=0,
        )
    except ValueError as exc:
        assert "workers" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка workers=0")


def test_build_tools_for_config_errors(tmp_path: Path, sample_db: Path) -> None:
    assert build_tools_for_config("clean") == []
    try:
        build_tools_for_config("rag", cleaned_path=tmp_path / "missing.md")
    except FileNotFoundError as exc:
        assert "missing.md" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка FileNotFoundError")
    try:
        build_tools_for_config("db", db_path=tmp_path / "missing.db", simulated=True)
    except FileNotFoundError as exc:
        assert "missing.db" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка FileNotFoundError")
    tool = build_tools_for_config("db", db_path=sample_db, simulated=True, db_limit=2)[0]
    assert tool.name == "search_knowledge"
    assert tool.simulated is True
    try:
        build_tools_for_config("bogus")
    except ValueError as exc:
        assert "bogus" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка ValueError")
