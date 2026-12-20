from __future__ import annotations

import io
import json
from pathlib import Path

from source.bench.judge import DryRunJudge, judge_answers
from source.bench.progress import ProgressTracker, format_clock, format_duration
from source.bench.schema import Task


def test_duration_and_clock_formatting() -> None:
    assert format_duration(12.34) == "12.3 с"
    assert format_duration(65) == "1 мин 05 с"
    assert format_duration(3720) == "1 ч 02 мин"
    assert format_clock(65) == "1:05"
    assert format_clock(3725) == "1:02:05"


def test_progress_tracker_prints_percent_and_writes_state(tmp_path: Path) -> None:
    stream = io.StringIO()
    tracker = ProgressTracker(tmp_path, "run", 2, stream=stream)
    tracker.start()
    state = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert state["phase"] == "run"
    assert state["status"] == "started"
    assert state["percent"] == 0.0
    assert state["done"] == 0
    assert state["total"] == 2

    tracker.update(
        config="clean",
        config_done=1,
        config_total=2,
        task_id="B001",
        status="ok",
        duration_s=1.25,
    )
    state = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert state["percent"] == 50.0
    assert state["done"] == 1
    assert state["config"] == "clean"
    assert state["config_done"] == 1
    assert state["config_percent"] == 50.0
    assert state["task_id"] == "B001"
    assert state["last_duration_s"] == 1.25

    tracker.update(
        config="clean",
        config_done=2,
        config_total=2,
        task_id="B002",
        status="ok",
        duration_s=2.0,
    )
    tracker.finish()
    state = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert state["percent"] == 100.0
    assert state["done"] == 2
    assert state["config_percent"] == 100.0
    assert state["status"] == "finished"

    text = stream.getvalue()
    assert "[run   0.0%]" in text
    assert "[run  50.0%]" in text
    assert "[run 100.0%]" in text
    assert "clean 1/2 (50.0%)" in text
    assert "B001 | ok 1.2 с" in text
    assert "всего 2/2" in text
    assert "осталось ~" in text
    assert "старт" in text
    assert "готово" in text


def test_progress_tracker_total_zero_does_not_fail(tmp_path: Path) -> None:
    stream = io.StringIO()
    tracker = ProgressTracker(tmp_path, "judge", 0, stream=stream)
    tracker.start()
    tracker.finish()
    state = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert state["total"] == 0
    assert state["percent"] == 100.0
    assert state["done"] == 0


def test_judge_answers_calls_on_result(tmp_path: Path) -> None:
    task = Task(
        id="T001",
        type="calculation",
        topic="sets",
        topic_ru="Множества",
        difficulty="task",
        origin="new",
        documents=("0002",),
        sections=("1.1",),
        kb_topics=("Множества",),
        prompt="Найдите A ∪ B.",
        reference="A ∪ B = {1, 2}.",
        answer="{1, 2}",
        key_points=("Ответ {1, 2}",),
    )
    answers = {
        "clean": [{"task_id": "T001", "answer": "Ответ: {1, 2}"}],
        "rag": [{"task_id": "T001", "answer": "Ответ: {1, 2}"}, {"task_id": "MISSING", "answer": "x"}],
    }
    seen: list[tuple[str, str, str]] = []

    def on_result(config: str, judgment: dict) -> None:
        seen.append((config, str(judgment.get("task_id")), str(judgment.get("verdict"))))

    results = judge_answers(task and [task], answers, DryRunJudge(), output_dir=tmp_path, on_result=on_result)
    assert len(results["clean"]) == 1
    assert len(results["rag"]) == 2
    assert seen == [
        ("clean", "T001", "correct"),
        ("rag", "T001", "correct"),
        ("rag", "MISSING", "judge_error"),
    ]
    assert (tmp_path / "judgments_clean.jsonl").exists()
    assert (tmp_path / "judgments_rag.jsonl").exists()
