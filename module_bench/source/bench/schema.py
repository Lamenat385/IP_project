"""Схема, загрузка и валидация датасета бенчмарка (75 заданий).

Формат датасета — JSONL (по одному объекту задания на строку). Каждое задание
привязано к содержательным документам корпуса (``0002``, ``0004``, ``0005``),
содержит полное условие, краткую сводку эталонного решения с ответом и список
ключевых пунктов для LLM-судьи.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

TASK_TYPES: tuple[str, ...] = ("calculation", "theory", "algorithm", "verification")
DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")
ORIGINS: tuple[str, ...] = ("new", "adapted", "document")

TOPICS: dict[str, str] = {
    "sets": "Множества и числовые множества",
    "functions_limits": "Функции, пределы и непрерывность",
    "derivatives": "Производная, дифференциал и исследование функций",
    "integrals": "Кратные и криволинейные интегралы",
    "linear_algebra": "Линейная алгебра: матрицы, системы, векторы",
    "analytic_geometry": "Аналитическая геометрия на плоскости",
    "conics": "Кривые второго порядка: эллипс, гипербола, парабола",
    "space_geometry": "Прямая и плоскость в пространстве",
}

KNOWN_DOCUMENTS: dict[str, str] = {
    "0002": "Сборник задач по высшей математике. Ч. II: математический анализ и дифференциальное исчисление (ТПУ)",
    "0004": "Практикум по высшей математике: задачи с решениями — кратные/криволинейные интегралы, матрицы, векторы, аналитическая геометрия (РХТУ)",
    "0005": "Практикум по высшей математике: задачи с решениями — векторы, ранг/базис, прямая на плоскости, кривые второго порядка, прямая и плоскость в пространстве (БГЭУ)",
}

_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "type",
    "topic",
    "topic_ru",
    "difficulty",
    "origin",
    "documents",
    "sections",
    "kb_topics",
    "prompt",
    "reference",
    "answer",
    "key_points",
)

_LIST_STR_FIELDS: tuple[str, ...] = (
    "documents",
    "sections",
    "kb_topics",
    "key_points",
)


class DatasetError(ValueError):
    """Ошибка загрузки или валидации датасета."""


@dataclass(frozen=True)
class Task:
    """Одно задание бенчмарка."""

    id: str
    type: str
    topic: str
    topic_ru: str
    difficulty: str
    origin: str
    documents: tuple[str, ...]
    sections: tuple[str, ...]
    kb_topics: tuple[str, ...]
    prompt: str
    reference: str
    answer: str
    key_points: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Вернуть задание в виде JSON-совместимого словаря."""

        return {
            "id": self.id,
            "type": self.type,
            "topic": self.topic,
            "topic_ru": self.topic_ru,
            "difficulty": self.difficulty,
            "origin": self.origin,
            "documents": list(self.documents),
            "sections": list(self.sections),
            "kb_topics": list(self.kb_topics),
            "prompt": self.prompt,
            "reference": self.reference,
            "answer": self.answer,
            "key_points": list(self.key_points),
        }


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_task(data: Mapping[str, Any], *, index: int | None = None) -> list[str]:
    """Проверить один объект задания и вернуть список ошибок."""

    errors: list[str] = []
    prefix = f"задание #{index}" if index is not None else "задание"
    if not isinstance(data, Mapping):
        return [f"{prefix}: ожидается JSON-объект"]

    task_id = data.get("id")
    if _is_nonempty_str(task_id):
        prefix = f"{prefix} ({task_id})"

    for name in _REQUIRED_FIELDS:
        if name not in data:
            errors.append(f"{prefix}: отсутствует поле '{name}'")

    for name in _LIST_STR_FIELDS:
        if name not in data:
            continue
        value = data[name]
        if not isinstance(value, list) or not value:
            errors.append(f"{prefix}: поле '{name}' должно быть непустым списком строк")
            continue
        if any(not _is_nonempty_str(item) for item in value):
            errors.append(f"{prefix}: поле '{name}' содержит пустую или нестроковую запись")

    for name in ("id", "type", "topic", "topic_ru", "difficulty", "origin", "prompt", "reference", "answer"):
        if name in data and not _is_nonempty_str(data[name]):
            errors.append(f"{prefix}: поле '{name}' должно быть непустой строкой")

    if _is_nonempty_str(data.get("type")) and data["type"] not in TASK_TYPES:
        errors.append(f"{prefix}: недопустимый type={data['type']!r} (ожидается одно из {TASK_TYPES})")
    if _is_nonempty_str(data.get("difficulty")) and data["difficulty"] not in DIFFICULTIES:
        errors.append(
            f"{prefix}: недопустимый difficulty={data['difficulty']!r} (ожидается одно из {DIFFICULTIES})"
        )
    if _is_nonempty_str(data.get("origin")) and data["origin"] not in ORIGINS:
        errors.append(f"{prefix}: недопустимый origin={data['origin']!r} (ожидается одно из {ORIGINS})")
    if _is_nonempty_str(data.get("topic")) and data["topic"] not in TOPICS:
        errors.append(f"{prefix}: неизвестная тема topic={data['topic']!r} (допустимо: {', '.join(TOPICS)})")
    if _is_nonempty_str(data.get("topic")) and data["topic"] in TOPICS:
        expected = TOPICS[data["topic"]]
        if data.get("topic_ru") != expected:
            errors.append(f"{prefix}: topic_ru должно быть {expected!r} для темы {data['topic']!r}")

    documents = data.get("documents")
    if isinstance(documents, list):
        for doc in documents:
            if doc not in KNOWN_DOCUMENTS:
                errors.append(f"{prefix}: документ {doc!r} не входит в корпус ({', '.join(KNOWN_DOCUMENTS)})")

    if isinstance(data.get("key_points"), list) and len(data["key_points"]) < 1:
        errors.append(f"{prefix}: key_points должен содержать хотя бы один критерий")

    return errors


def task_from_dict(data: Mapping[str, Any]) -> Task:
    """Создать :class:`Task` из словаря, проверив его схему."""

    errors = validate_task(data)
    if errors:
        raise DatasetError("; ".join(errors))
    return Task(
        id=str(data["id"]),
        type=str(data["type"]),
        topic=str(data["topic"]),
        topic_ru=str(data["topic_ru"]),
        difficulty=str(data["difficulty"]),
        origin=str(data["origin"]),
        documents=tuple(str(x) for x in data["documents"]),
        sections=tuple(str(x) for x in data["sections"]),
        kb_topics=tuple(str(x) for x in data["kb_topics"]),
        prompt=str(data["prompt"]),
        reference=str(data["reference"]),
        answer=str(data["answer"]),
        key_points=tuple(str(x) for x in data["key_points"]),
    )


def validate_tasks(tasks: Sequence[Task]) -> list[str]:
    """Проверить список заданий, включая уникальность идентификаторов."""

    errors: list[str] = []
    seen: dict[str, int] = {}
    for index, task in enumerate(tasks, 1):
        if task.id in seen:
            errors.append(f"дублирующийся id {task.id!r}: позиции {seen[task.id]} и {index}")
        else:
            seen[task.id] = index
        for raw_field in ("documents", "sections", "kb_topics", "key_points"):
            if not getattr(task, raw_field):
                errors.append(f"задание {task.id}: пустое поле {raw_field}")
    return errors


def load_tasks(path: str | Path) -> list[Task]:
    """Загрузить JSONL-датасет и проверить его целостность.

    Пустые строки пропускаются. При ошибках формата/валидации выбрасывается
    :class:`DatasetError` со списком всех найденных проблем.
    """

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetError(f"файл датасета не найден: {dataset_path}")

    tasks: list[Task] = []
    errors: list[str] = []
    raw_objects: list[Mapping[str, Any]] = []
    for line_no, raw_line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("\ufeff"):
            line = line.lstrip("\ufeff")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"строка {line_no}: некорректный JSON ({exc.msg})")
            continue
        line_errors = validate_task(obj, index=line_no)
        if line_errors:
            errors.extend(line_errors)
            continue
        raw_objects.append(obj)

    seen_ids: dict[str, int] = {}
    for obj in raw_objects:
        task = task_from_dict(obj)
        if task.id in seen_ids:
            errors.append(f"строка {seen_ids[task.id]}: дублирующийся id {task.id!r}")
            continue
        seen_ids[task.id] = len(tasks) + 1
        tasks.append(task)

    errors.extend(validate_tasks(tasks))
    if errors:
        raise DatasetError("Ошибки датасета:\n" + "\n".join(f"  - {e}" for e in errors))
    return tasks


def dataset_stats(tasks: Sequence[Task]) -> dict[str, Any]:
    """Посчитать статистику по датасету для CLI/отчёта."""

    return {
        "total": len(tasks),
        "types": dict(Counter(t.type for t in tasks)),
        "difficulties": dict(Counter(t.difficulty for t in tasks)),
        "topics": dict(Counter(t.topic for t in tasks)),
        "origins": dict(Counter(t.origin for t in tasks)),
        "documents": dict(Counter(doc for t in tasks for doc in t.documents)),
        "prompt_chars_avg": round(sum(len(t.prompt) for t in tasks) / len(tasks), 1) if tasks else 0.0,
        "reference_chars_avg": round(sum(len(t.reference) for t in tasks) / len(tasks), 1) if tasks else 0.0,
    }


def filter_tasks(
    tasks: Sequence[Task],
    *,
    ids: Iterable[str] | None = None,
    topics: Iterable[str] | None = None,
    types: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[Task]:
    """Отобрать подмножество заданий (для дымовых прогонов и отладки)."""

    ids_set = set(ids) if ids is not None else None
    topics_set = set(topics) if topics is not None else None
    types_set = set(types) if types is not None else None
    diffs_set = set(difficulties) if difficulties is not None else None

    selected: list[Task] = []
    for task in tasks:
        if ids_set is not None and task.id not in ids_set:
            continue
        if topics_set is not None and task.topic not in topics_set:
            continue
        if types_set is not None and task.type not in types_set:
            continue
        if diffs_set is not None and task.difficulty not in diffs_set:
            continue
        selected.append(task)
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    return selected
