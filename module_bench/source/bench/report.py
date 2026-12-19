"""Сводные метрики и отчёты бенчмарка (JSON + Markdown).

Основные метрики по каждой конфигурации (clean / rag / db):

* правильность — средний балл LLM-судьи 0–5 и процент от максимума;
* отсутствие галлюцинаций — доля решений с пустым списком ``hallucinations``;
* логическая безупречность — доля решений с пустым списком ``logic_errors``;
* вердикты судьи (correct / partial / incorrect);
* стоимость — средние вызовы модели, вызовы инструментов, символы контекста,
  длительность.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .schema import Task


def _safe_mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _rate(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def _metric_block(
    judgments: Sequence[Mapping[str, Any]],
    answers_by_task: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    total = len(judgments)
    valid = [j for j in judgments if j.get("correctness") is not None]
    judged = len(valid)
    judge_errors = total - judged

    correctness_mean = _safe_mean([float(j["correctness"]) for j in valid])
    hallucination_free = sum(1 for j in valid if j.get("hallucination_free"))
    logically_sound = sum(1 for j in valid if j.get("logically_sound"))
    answer_matches = sum(1 for j in valid if j.get("answer_matches"))
    verdicts = {"correct": 0, "partial": 0, "incorrect": 0}
    for judgment in valid:
        verdict = judgment.get("verdict")
        if verdict in verdicts:
            verdicts[verdict] += 1

    answers = [answers_by_task[j["task_id"]] for j in judgments if j.get("task_id") in answers_by_task]
    model_calls = [float(a.get("model_calls", 0) or 0) for a in answers]
    tool_calls = [float(a.get("tool_call_count", 0) or 0) for a in answers]
    context_chars = [float(a.get("context_chars", 0) or 0) for a in answers]
    durations = [float(a.get("duration_s", 0.0) or 0.0) for a in answers]

    return {
        "total": total,
        "judged": judged,
        "judge_errors": judge_errors,
        "correctness_mean": correctness_mean,
        "correctness_pct": round(correctness_mean / 5.0 * 100.0, 2) if judged else 0.0,
        "hallucination_free_count": hallucination_free,
        "hallucination_free_rate": _rate(hallucination_free, judged),
        "logically_sound_count": logically_sound,
        "logically_sound_rate": _rate(logically_sound, judged),
        "answer_matches_count": answer_matches,
        "answer_matches_rate": _rate(answer_matches, judged),
        "verdicts": verdicts,
        "correct_rate": _rate(verdicts["correct"], judged),
        "partial_rate": _rate(verdicts["partial"], judged),
        "incorrect_rate": _rate(verdicts["incorrect"], judged),
        "judge_error_rate": _rate(judge_errors, total),
        "avg_model_calls": _safe_mean(model_calls),
        "avg_tool_calls": _safe_mean(tool_calls),
        "avg_context_chars": _safe_mean(context_chars),
        "avg_duration_s": _safe_mean(durations),
        "dry_run": bool(total and all(bool(j.get("dry_run")) for j in judgments)),
    }


def _grouped(
    tasks_by_id: Mapping[str, Task],
    judgments: Sequence[Mapping[str, Any]],
    answers_by_task: Mapping[str, Mapping[str, Any]],
    key: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for judgment in judgments:
        task = tasks_by_id.get(str(judgment.get("task_id", "")))
        group_key = getattr(task, key) if task is not None else "unknown"
        groups.setdefault(str(group_key), []).append(judgment)
    return {
        group_key: _metric_block(group_judgments, answers_by_task)
        for group_key, group_judgments in sorted(groups.items())
    }


def build_report(
    tasks: Sequence[Task],
    answers_by_config: Mapping[str, Sequence[Mapping[str, Any]]],
    judgments_by_config: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Собрать структуру отчёта (сводка + разбивки по типам/сложности/темам)."""

    tasks_by_id = {task.id: task for task in tasks}
    config_names = sorted(set(answers_by_config) | set(judgments_by_config))
    report: dict[str, Any] = {
        "dataset": {"total": len(tasks)},
        "configs": {},
    }
    for config_name in config_names:
        answers = list(answers_by_config.get(config_name, []))
        judgments = list(judgments_by_config.get(config_name, []))
        answers_by_task = {str(a.get("task_id")): a for a in answers}
        report["configs"][config_name] = {
            "summary": _metric_block(judgments, answers_by_task),
            "by_type": _grouped(tasks_by_id, judgments, answers_by_task, "type"),
            "by_difficulty": _grouped(tasks_by_id, judgments, answers_by_task, "difficulty"),
            "by_topic": _grouped(tasks_by_id, judgments, answers_by_task, "topic"),
            "dry_run_answers": bool(answers and all(bool(a.get("dry_run")) for a in answers)),
        }
    return report


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    """Отрендерить отчёт в Markdown."""

    lines: list[str] = ["# Отчёт бенчмарка", ""]
    configs: Mapping[str, Any] = report.get("configs", {})
    dry_run = bool(configs) and all(
        bool(data.get("summary", {}).get("dry_run")) or bool(data.get("dry_run_answers"))
        for data in configs.values()
    )
    if dry_run:
        lines.extend(
            [
                "> ⚠️ Это **dry-run** отчёт: реальные прогоны модели и LLM-судьи не выполнялись, "
                "числа получены на заглушках. Используйте его только для проверки конвейера.",
                "",
            ]
        )

    rows: list[list[str]] = []
    for name, data in configs.items():
        s = data["summary"]
        verdicts = s["verdicts"]
        rows.append(
            [
                name,
                str(s["total"]),
                f"{s['correctness_mean']:.2f} / 5 ({s['correctness_pct']:.1f}%)",
                _pct(s["hallucination_free_rate"]),
                _pct(s["logically_sound_rate"]),
                f"{verdicts['correct']} / {verdicts['partial']} / {verdicts['incorrect']}",
                f"{s['avg_model_calls']:.2f}",
                f"{s['avg_tool_calls']:.2f}",
                f"{s['avg_context_chars']:.0f}",
            ]
        )
    lines.extend(
        _md_table(
            [
                "Конфигурация",
                "Заданий",
                "Правильность (ср.)",
                "Без галлюцинаций",
                "Логически безошибочны",
                "Вердикты correct / partial / incorrect",
                "Ср. вызовов модели",
                "Ср. вызовов инструментов",
                "Ср. символов контекста",
            ],
            rows,
        )
    )
    lines.append("")

    for section_key, title in (
        ("by_type", "По типам заданий"),
        ("by_difficulty", "По сложности"),
        ("by_topic", "По темам"),
    ):
        lines.extend([f"## {title}", ""])
        section_rows: list[list[str]] = []
        any_rows = False
        for name, data in configs.items():
            groups = data.get(section_key, {})
            for group_name, metrics in groups.items():
                any_rows = True
                section_rows.append(
                    [
                        name,
                        group_name,
                        str(metrics["judged"]),
                        f"{metrics['correctness_mean']:.2f}",
                        _pct(metrics["hallucination_free_rate"]),
                        _pct(metrics["logically_sound_rate"]),
                    ]
                )
        if not any_rows:
            lines.append("_Нет данных._")
        else:
            lines.extend(
                _md_table(
                    ["Конфигурация", "Группа", "Оценено", "Правильность (ср.)", "Без галлюцинаций", "Логически безошибочны"],
                    section_rows,
                )
            )
        lines.append("")

    lines.extend(
        [
            "## Методика",
            "",
            "- Оценка выставляется только LLM-судьёй (старшая модель) по эталонной сводке и ключевым пунктам задания.",
            "- **Правильность** — средний балл судьи 0–5; 5 — полностью верное и полное решение.",
            "- **Без галлюцинаций** — доля решений, в которых судья не нашёл выдуманных фактов, формул, определений или источников.",
            "- **Логически безошибочны** — доля решений без логических и математических ошибок.",
            "- **Вердикты**: `correct` — верно и без замечаний; `partial` — частично верно; `incorrect` — неверно.",
            "- RAG и DB получают одинаковый бюджет контекста инструментов (по умолчанию 6000 символов).",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: Mapping[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Сохранить ``report.json`` и ``report.md`` в каталог *out_dir*."""

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "report.json"
    md_path = directory / "report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report) + "\n", encoding="utf-8")
    return json_path, md_path
