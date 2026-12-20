from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from source.bench.judge import (
    JUDGE_SCHEMA,
    DryRunJudge,
    build_judge_prompt,
    judge_answers,
    judge_one,
    normalize_judgment,
)
from source.bench.report import build_report, render_markdown, write_report
from source.bench.schema import filter_tasks, load_tasks


def _load_tasks():
    path = Path(__file__).resolve().parents[1] / "data" / "tasks.jsonl"
    return filter_tasks(load_tasks(path), ids=["B001", "B002", "B003"])


class FakeJudge:
    model_name = "fake-senior-judge"
    dry_run = False

    def __init__(self, response: Any = None) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, *, system: str, user: str, schema: dict[str, Any], name: str = "result") -> Any:
        self.calls.append({"system": system, "user": user, "schema": schema, "name": name})
        return self.response


def test_judge_prompt_contains_reference_and_answer() -> None:
    task = _load_tasks()[0]
    system, user = build_judge_prompt(task, "Моё решение: ответ {1, 2}.")
    assert "старший эксперт" in system.lower()
    assert task.prompt in user
    assert task.reference in user
    assert task.answer in user
    assert all(point in user for point in task.key_points)
    assert "Моё решение" in user


def test_normalize_judgment_validation() -> None:
    valid = {
        "correctness": 4,
        "answer_matches": True,
        "hallucinations": [],
        "logic_errors": [],
        "verdict": "correct",
        "reasoning": "  Верно.  ",
    }
    normalized = normalize_judgment(valid)
    assert normalized["correctness"] == 4
    assert normalized["hallucination_free"] is True
    assert normalized["logically_sound"] is True
    assert normalized["reasoning"] == "Верно."

    with_hallucination = dict(valid, hallucinations=["неверная формула"], logic_errors=["ошибка"])
    normalized2 = normalize_judgment(with_hallucination)
    assert normalized2["hallucination_free"] is False
    assert normalized2["logically_sound"] is False

    for broken in (
        dict(valid, correctness=6),
        dict(valid, correctness=-1),
        dict(valid, correctness=True),
        dict(valid, correctness=3.5),
        dict(valid, answer_matches="yes"),
        dict(valid, verdict="excellent"),
        dict(valid, hallucinations="нет"),
        dict(valid, logic_errors=[1]),
    ):
        try:
            normalize_judgment(broken)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"ожидалась ошибка валидации для {broken!r}")

    # Внешние OpenAI-совместимые судьи могут вернуть summary вместо reasoning
    # и опустить answer_matches — нормализуем без сбоя.
    external = {
        "verdict": "correct",
        "correctness": 5,
        "hallucinations": [],
        "logic_errors": [],
        "summary": "Всё верно.",
    }
    normalized_external = normalize_judgment(external)
    assert normalized_external["answer_matches"] is True
    assert normalized_external["reasoning"] == "Всё верно."
    partial_external = dict(external, verdict="partial", correctness=3)
    assert normalize_judgment(partial_external)["answer_matches"] is False


def test_parallel_judge_answers_preserves_order_and_runs_concurrently(tmp_path: Path) -> None:
    class SlowJudge:
        model_name = "slow-judge"
        dry_run = False

        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0
            self.calls = 0

        def chat_json(self, *, system: str, user: str, schema: dict[str, Any], name: str = "result") -> Any:
            with self.lock:
                self.active += 1
                self.calls += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.05)
            with self.lock:
                self.active -= 1
            return {
                "correctness": 5,
                "answer_matches": True,
                "hallucinations": [],
                "logic_errors": [],
                "verdict": "correct",
                "reasoning": "Верно.",
            }

    tasks = _load_tasks()
    answers = {"clean": [{"task_id": task.id, "answer": "Ответ"} for task in tasks]}
    judge = SlowJudge()
    seen: list[str] = []
    results = judge_answers(
        tasks,
        answers,
        judge,
        output_dir=tmp_path,
        on_result=lambda name, record: seen.append(record["task_id"]),
        workers=3,
    )
    assert [record["task_id"] for record in results["clean"]] == [t.id for t in tasks]
    assert sorted(seen) == sorted(t.id for t in tasks)
    assert judge.calls == 3
    assert judge.max_active >= 2
    assert len((tmp_path / "judgments_clean.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    try:
        judge_answers(tasks, answers, judge, workers=0)
    except ValueError as exc:
        assert "workers" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка workers=0")


def test_judge_one_and_judge_answers_outputs(tmp_path: Path) -> None:
    tasks = _load_tasks()
    response = {
        "correctness": 5,
        "answer_matches": True,
        "hallucinations": [],
        "logic_errors": [],
        "verdict": "correct",
        "reasoning": "Полностью верно.",
    }
    judge = FakeJudge(response)
    judgment = judge_one(tasks[0], "Ответ: {1, 2}", judge)
    assert judgment["task_id"] == "B001"
    assert judgment["judge_error"] is None
    assert judgment["correctness"] == 5
    assert judgment["hallucination_free"] is True
    assert judgment["logically_sound"] is True
    assert judgment["dry_run"] is False
    assert judgment["judge_model"] == "fake-senior-judge"
    assert judge.calls[0]["schema"] == JUDGE_SCHEMA

    answers = {"clean": [{"task_id": t.id, "answer": "решение"} for t in tasks]}
    judgments = judge_answers(tasks, answers, judge, output_dir=tmp_path)
    assert len(judgments["clean"]) == 3
    assert all(j["config"] == "clean" for j in judgments["clean"])
    saved = (tmp_path / "judgments_clean.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(saved) == 3
    assert json.loads(saved[0])["correctness"] == 5


def test_judge_errors_are_recorded_not_raised(tmp_path: Path) -> None:
    tasks = _load_tasks()
    bad_judge = FakeJudge({"correctness": 99})
    judgment = judge_one(tasks[0], "ответ", bad_judge)
    assert judgment["verdict"] == "judge_error"
    assert judgment["correctness"] is None
    assert judgment["judge_error"]

    class BrokenJudge:
        model_name = "broken-judge"

        def chat_json(self, **kwargs):
            raise RuntimeError("сервер недоступен")

    judgments = judge_answers(
        tasks,
        {"clean": [{"task_id": "B001", "answer": "x"}, {"task_id": "MISSING", "answer": "y"}]},
        BrokenJudge(),
    )
    records = judgments["clean"]
    assert len(records) == 2
    assert all(r["verdict"] == "judge_error" for r in records)
    assert "сервер недоступен" in records[0]["judge_error"]
    assert "отсутствует в датасете" in records[1]["judge_error"]


def test_dry_run_judge_stub() -> None:
    tasks = _load_tasks()
    judge = DryRunJudge()
    judgment = judge_one(tasks[0], "любой ответ", judge)
    assert judgment["dry_run"] is True
    assert judgment["verdict"] == "correct"
    assert judgment["correctness"] == 5
    assert judge.calls == 1


def _answer(task_id: str, *, model_calls: int = 1, tool_calls: int = 0, context_chars: int = 0, dry_run: bool = False):
    return {
        "task_id": task_id,
        "config": "test",
        "dry_run": dry_run,
        "answer": "решение",
        "model_calls": model_calls,
        "tool_call_count": tool_calls,
        "context_chars": context_chars,
        "duration_s": 0.5,
    }


def _judgment(
    task_id: str,
    *,
    correctness: int | None,
    verdict: str,
    hallucinations: list[str] | None = None,
    logic_errors: list[str] | None = None,
    dry_run: bool = False,
):
    hallucinations = hallucinations or []
    logic_errors = logic_errors or []
    return {
        "task_id": task_id,
        "dry_run": dry_run,
        "correctness": correctness,
        "answer_matches": correctness is not None and correctness >= 3,
        "hallucinations": hallucinations,
        "logic_errors": logic_errors,
        "hallucination_free": correctness is not None and not hallucinations,
        "logically_sound": correctness is not None and not logic_errors,
        "verdict": verdict,
        "reasoning": "ok",
        "judge_error": None if correctness is not None else "timeout",
    }


def test_build_report_aggregates_metrics_and_groups(tmp_path: Path) -> None:
    tasks = _load_tasks()
    answers = {
        "clean": [_answer("B001", model_calls=1), _answer("B002", model_calls=2), _answer("B003", model_calls=3)],
        "rag": [
            _answer("B001", model_calls=2, tool_calls=1, context_chars=500),
            _answer("B002", model_calls=2, tool_calls=1, context_chars=700),
            _answer("B003", model_calls=2, tool_calls=1, context_chars=900),
        ],
    }
    judgments = {
        "clean": [
            _judgment("B001", correctness=5, verdict="correct"),
            _judgment("B002", correctness=2, verdict="incorrect", hallucinations=["выдуманная формула"], logic_errors=["ошибка"]),
            _judgment("B003", correctness=None, verdict="judge_error"),
        ],
        "rag": [
            _judgment("B001", correctness=5, verdict="correct"),
            _judgment("B002", correctness=4, verdict="correct"),
            _judgment("B003", correctness=5, verdict="correct"),
        ],
    }
    report = build_report(tasks, answers, judgments)
    clean = report["configs"]["clean"]["summary"]
    assert clean["total"] == 3
    assert clean["judged"] == 2
    assert clean["judge_errors"] == 1
    assert clean["judge_error_rate"] == round(1 / 3, 4)
    assert clean["correctness_mean"] == 3.5
    assert clean["correctness_pct"] == 70.0
    assert clean["hallucination_free_rate"] == 0.5
    assert clean["logically_sound_rate"] == 0.5
    assert clean["answer_matches_rate"] == 0.5
    assert clean["verdicts"] == {"correct": 1, "partial": 0, "incorrect": 1}
    assert clean["correct_rate"] == 0.5
    assert clean["incorrect_rate"] == 0.5
    assert clean["avg_model_calls"] == 2.0
    assert clean["dry_run"] is False

    rag = report["configs"]["rag"]["summary"]
    assert rag["correctness_mean"] == round(14 / 3, 4)
    assert rag["hallucination_free_rate"] == 1.0
    assert rag["logically_sound_rate"] == 1.0
    assert rag["correct_rate"] == 1.0
    assert rag["avg_tool_calls"] == 1.0
    assert rag["avg_context_chars"] == 700.0

    # Разбивка по типам: B001 и B002 — calculation, B003 — theory.
    assert report["configs"]["clean"]["by_type"]["calculation"]["judged"] == 2
    assert report["configs"]["clean"]["by_type"]["calculation"]["correctness_mean"] == 3.5
    assert report["configs"]["clean"]["by_type"]["theory"]["judged"] == 0
    assert report["configs"]["rag"]["by_type"]["calculation"]["correct_rate"] == 1.0
    assert report["configs"]["rag"]["by_difficulty"]["medium"]["total"] == 1
    assert report["configs"]["rag"]["by_difficulty"]["hard"]["total"] == 2
    assert set(report["configs"]["rag"]["by_topic"]) == {"sets"}

    md = render_markdown(report)
    assert "# Отчёт бенчмарка" in md
    assert "| clean | 3 |" in md
    assert "По типам заданий" in md
    assert "DRY-RUN" not in md

    json_path, md_path = write_report(report, tmp_path)
    assert json_path.exists() and md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["configs"]["rag"]["summary"]["correct_rate"] == 1.0


def test_render_markdown_warns_on_dry_run() -> None:
    tasks = _load_tasks()
    answers = {"clean": [_answer("B001", dry_run=True)]}
    judgments = {"clean": [_judgment("B001", correctness=5, verdict="correct", dry_run=True)]}
    report = build_report(tasks, answers, judgments)
    md = render_markdown(report)
    assert "dry-run" in md.lower()
    assert "чисел" in md.lower() or "заглушк" in md.lower()
