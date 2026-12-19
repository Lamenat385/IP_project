from __future__ import annotations

import json
from pathlib import Path

import pytest

from source.bench.schema import (
    DIFFICULTIES,
    KNOWN_DOCUMENTS,
    ORIGINS,
    TASK_TYPES,
    TOPICS,
    DatasetError,
    dataset_stats,
    filter_tasks,
    load_tasks,
    validate_task,
    validate_tasks,
)


def test_dataset_loads_75_valid_tasks(dataset_path: Path) -> None:
    tasks = load_tasks(dataset_path)
    assert len(tasks) == 75
    assert [task.id for task in tasks] == [f"B{i:03d}" for i in range(1, 76)]
    assert validate_tasks(tasks) == []

    stats = dataset_stats(tasks)
    assert stats["total"] == 75
    assert stats["types"] == {"calculation": 37, "theory": 15, "algorithm": 11, "verification": 12}
    assert stats["difficulties"] == {"medium": 17, "hard": 58}
    assert "easy" not in stats["difficulties"]
    assert stats["topics"] == {
        "sets": 6,
        "functions_limits": 12,
        "derivatives": 12,
        "integrals": 11,
        "linear_algebra": 11,
        "analytic_geometry": 9,
        "conics": 9,
        "space_geometry": 5,
    }
    assert stats["origins"] == {"new": 45, "adapted": 14, "document": 16}
    assert stats["documents"] == {"0002": 30, "0004": 15, "0005": 30}

    # Каждая тема и тип встречаются, все три содержательных документа покрыты.
    assert set(stats["topics"]) == set(TOPICS)
    assert set(stats["types"]) == set(TASK_TYPES)
    assert set(stats["difficulties"]) <= set(DIFFICULTIES)
    assert set(stats["origins"]) == set(ORIGINS)
    assert set(stats["documents"]) == set(KNOWN_DOCUMENTS)


def test_task_fields_are_complete_and_grounded(dataset_path: Path) -> None:
    tasks = load_tasks(dataset_path)
    for task in tasks:
        assert task.prompt.strip()
        assert task.reference.strip()
        assert task.answer.strip()
        assert len(task.key_points) >= 1
        assert len(task.sections) >= 1
        assert len(task.kb_topics) >= 1
        assert task.topic_ru == TOPICS[task.topic]
        assert set(task.documents) <= set(KNOWN_DOCUMENTS)
        assert task.prompt not in task.reference  # эталон не дублирует условие
        assert task.answer not in ("", "?")


def test_validate_task_reports_errors() -> None:
    base = {
        "id": "X001",
        "type": "calculation",
        "topic": "sets",
        "topic_ru": TOPICS["sets"],
        "difficulty": "easy",
        "origin": "new",
        "documents": ["0002"],
        "sections": ["1.1. Множества"],
        "kb_topics": ["Операции над множествами"],
        "prompt": "Условие",
        "reference": "Эталон",
        "answer": "Ответ",
        "key_points": ["Пункт"],
    }
    assert validate_task(base) == []

    bad_type = dict(base, type="essay")
    assert any("type" in err for err in validate_task(bad_type))

    bad_topic = dict(base, topic="unknown_topic")
    assert any("topic" in err for err in validate_task(bad_topic))

    bad_ru = dict(base, topic_ru="Другое название")
    assert any("topic_ru" in err for err in validate_task(bad_ru))

    bad_doc = dict(base, documents=["9999"])
    assert any("9999" in err for err in validate_task(bad_doc))

    missing = dict(base)
    missing.pop("answer")
    assert any("answer" in err for err in validate_task(missing))

    empty_list = dict(base, key_points=[])
    assert any("key_points" in err for err in validate_task(empty_list))


def test_load_tasks_rejects_duplicate_ids_and_bad_json(tmp_path: Path) -> None:
    task = {
        "id": "D001",
        "type": "theory",
        "topic": "sets",
        "topic_ru": TOPICS["sets"],
        "difficulty": "easy",
        "origin": "document",
        "documents": ["0002"],
        "sections": ["1.1. Множества"],
        "kb_topics": ["Множества"],
        "prompt": "Условие",
        "reference": "Эталон",
        "answer": "Ответ",
        "key_points": ["Пункт"],
    }
    dup_path = tmp_path / "dup.jsonl"
    line = json.dumps(task, ensure_ascii=False)
    dup_path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="дублирующийся id"):
        load_tasks(dup_path)

    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="некорректный JSON"):
        load_tasks(bad_path)

    with pytest.raises(DatasetError, match="не найден"):
        load_tasks(tmp_path / "missing.jsonl")


def test_filter_tasks(dataset_path: Path) -> None:
    tasks = load_tasks(dataset_path)
    subset = filter_tasks(tasks, topics=["conics"], types=["calculation"], difficulties=["hard"])
    assert subset
    assert all(t.topic == "conics" and t.type == "calculation" and t.difficulty == "hard" for t in subset)
    limited = filter_tasks(tasks, ids=["B001", "B002", "B003"], limit=2)
    assert [t.id for t in limited] == ["B001", "B002"]
    assert filter_tasks(tasks, limit=0) == []
