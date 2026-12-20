"""LLM-судья (старшая модель) для оценки решений агента.

Судья получает условие задания, краткую сводку эталонного решения с ответом,
ключевые пункты и развёрнутое решение агента. Он возвращает строгий JSON:

* ``correctness`` (0–5) — правильность решения и совпадение ответа;
* ``answer_matches`` — совпадает ли итоговый ответ с эталонным;
* ``hallucinations`` — список выдуманных/неверных фактов, формул, определений,
  источников (пустой список = галлюцинаций нет);
* ``logic_errors`` — список логических/математических ошибок и необоснованных
  шагов (пустой список = решение логично и безошибочно);
* ``verdict`` — ``correct`` / ``partial`` / ``incorrect``;
* ``reasoning`` — краткое обоснование оценки.

Метрики отчёта строятся из этих полей: правильность, доля решений без
галлюцинаций и доля логически безупречных решений.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .runner import write_jsonl
from .schema import Task

JUDGE_SYSTEM_PROMPT = (
    "Ты — старший эксперт-математик и строгий судья бенчмарка. Твоя задача — "
    "оценить развёрнутое решение агента по эталону. Оценивай только математическую "
    "и логическую корректность, полноту и отсутствие галлюцинаций; не требуй "
    "дословного совпадения формулировок. Эквивалентные формы ответа (например, "
    "1/√2 и √2/2, 0,5 и 1/2) считаются совпадающими. Если в решении есть "
    "выдуманные факты, неверные формулы, ссылки на несуществующие источники или "
    "утверждения, противоречащие эталону и математике, перечисли их в "
    "hallucinations. Если есть логические пропуски, ошибки в вычислениях, "
    "неверные выводы или противоречия, перечисли их в logic_errors. Пустой список "
    "означает отсутствие соответствующих проблем. "
    "Шкала correctness — целое число от 0 до 5: 5 — полностью верное и полное "
    "решение; 4 — верное решение с мелкими недочётами/несущественными пропусками; "
    "3 — частично верное (верна идея или часть шагов, но есть существенные "
    "пробелы); 2 — с существенными ошибками, но есть верные фрагменты; "
    "1 — почти неверное; 0 — полностью неверное или пустой ответ. "
    "Шкала согласована с verdict: при verdict=correct ставь correctness 4 или 5; "
    "при verdict=partial — 2 или 3; при verdict=incorrect — 0, 1 или 2. "
    "Если твой разбор говорит, что решение верное и без галлюцинаций/логических "
    "ошибок, не ставь correctness 0 или 1. Верни только JSON по схеме."
)

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "correctness": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": (
                "Правильность и полнота решения по шкале 0–5: 5 — полностью верно и полно; "
                "4 — верно с мелкими недочётами; 3 — частично верно; 2 — существенные ошибки; "
                "1 — почти неверно; 0 — полностью неверно или пусто. Согласовано с verdict: "
                "correct → 4–5, partial → 2–3, incorrect → 0–2."
            ),
        },
        "answer_matches": {
            "type": "boolean",
            "description": "Совпадает ли итоговый ответ с эталонным (с учётом эквивалентных форм).",
        },
        "hallucinations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Выдуманные/неверные факты, формулы, определения или источники; пусто — галлюцинаций нет.",
        },
        "logic_errors": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Логические и математические ошибки, необоснованные шаги; пусто — решение логично и безошибочно.",
        },
        "verdict": {
            "type": "string",
            "enum": ["correct", "partial", "incorrect"],
            "description": "Итоговый вердикт: correct — верно и без галлюцинаций/логических ошибок; partial — частично; incorrect — неверно.",
        },
        "reasoning": {
            "type": "string",
            "description": "Краткое обоснование оценки на русском языке.",
        },
    },
    "required": [
        "correctness",
        "answer_matches",
        "hallucinations",
        "logic_errors",
        "verdict",
        "reasoning",
    ],
    "additionalProperties": False,
}


def build_judge_prompt(task: Task, answer: str) -> tuple[str, str]:
    """Собрать системный и пользовательский промпты для судьи."""

    key_points = "\n".join(f"- {point}" for point in task.key_points)
    user = (
        f"Задание {task.id}\n"
        f"Тип: {task.type}; тема: {task.topic_ru}; сложность: {task.difficulty}; "
        f"происхождение: {task.origin}\n"
        f"Документы корпуса: {', '.join(task.documents)}; разделы: {'; '.join(task.sections)}\n\n"
        f"УСЛОВИЕ ЗАДАНИЯ:\n{task.prompt}\n\n"
        f"КРАТКАЯ СВОДКА ЭТАЛОННОГО РЕШЕНИЯ:\n{task.reference}\n\n"
        f"ЭТАЛОННЫЙ ОТВЕТ:\n{task.answer}\n\n"
        f"КЛЮЧЕВЫЕ ПУНКТЫ ДЛЯ ПРОВЕРКИ:\n{key_points}\n\n"
        f"РЕШЕНИЕ АГЕНТА (оценивается):\n{answer if answer.strip() else '<пустой ответ>'}\n\n"
        "Оцени решение агента строго по критериям и верни только JSON-объект с "
        "ключами correctness (целое 0–5), answer_matches (boolean), hallucinations "
        "(массив строк), logic_errors (массив строк), verdict (correct/partial/incorrect) "
        "и reasoning (строка). Не переименовывай ключи и не добавляй лишние. "
        "Помни о согласованности: correctness=4 или 5 при verdict=correct, 2 или 3 "
        "при verdict=partial, 0–2 при verdict=incorrect."
    )
    return JUDGE_SYSTEM_PROMPT, user


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("ожидается список строк")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("элемент списка должен быть строкой")
        if item.strip():
            result.append(item.strip())
    return result


def normalize_judgment(response: Any) -> dict[str, Any]:
    """Проверить и нормализовать ответ судьи."""

    if not isinstance(response, Mapping):
        raise ValueError("ответ судьи должен быть JSON-объектом")
    if "correctness" not in response:
        raise ValueError("в ответе судьи отсутствует correctness")
    raw_correctness = response.get("correctness")
    if isinstance(raw_correctness, bool) or not isinstance(raw_correctness, (int, float)):
        raise ValueError("correctness должен быть целым числом 0..5")
    correctness = int(raw_correctness)
    if correctness != raw_correctness or not 0 <= correctness <= 5:
        raise ValueError("correctness должен быть целым числом 0..5")

    verdict = response.get("verdict")
    if verdict not in ("correct", "partial", "incorrect"):
        raise ValueError("verdict должен быть correct/partial/incorrect")

    raw_matches = response.get("answer_matches")
    if raw_matches is None:
        # Некоторые OpenAI-совместимые судьи опускают поле; выводим из вердикта.
        raw_matches = verdict == "correct" and correctness >= 4
    elif not isinstance(raw_matches, bool):
        raise ValueError("answer_matches должен быть boolean")

    reasoning = response.get("reasoning")
    if reasoning is None:
        # Внешние модели могут назвать поле summary/explanation.
        reasoning = response.get("summary")
        if reasoning is None:
            reasoning = response.get("explanation") or ""
    if not isinstance(reasoning, str):
        raise ValueError("reasoning должен быть строкой")

    hallucinations = _string_list(response.get("hallucinations"))
    logic_errors = _string_list(response.get("logic_errors"))
    return {
        "correctness": correctness,
        "answer_matches": raw_matches,
        "hallucinations": hallucinations,
        "logic_errors": logic_errors,
        "hallucination_free": len(hallucinations) == 0,
        "logically_sound": len(logic_errors) == 0,
        "verdict": verdict,
        "reasoning": reasoning.strip(),
    }


def _call_judge(judge_model: Any, system: str, user: str) -> Any:
    if hasattr(judge_model, "chat_json"):
        return judge_model.chat_json(
            system=system,
            user=user,
            schema=JUDGE_SCHEMA,
            name="bench_judgment",
        )
    if callable(judge_model):
        return judge_model(system=system, user=user, schema=JUDGE_SCHEMA, name="bench_judgment")
    raise TypeError("judge_model должен иметь метод chat_json или быть callable")


def judge_one(task: Task, answer: str, judge_model: Any) -> dict[str, Any]:
    """Оценить один ответ; ошибки судьи фиксируются в поле ``judge_error``."""

    system, user = build_judge_prompt(task, answer)
    base: dict[str, Any] = {
        "task_id": task.id,
        "dry_run": bool(getattr(judge_model, "dry_run", False)),
        "judge_model": str(getattr(judge_model, "model_name", type(judge_model).__name__)),
    }
    try:
        response = _call_judge(judge_model, system, user)
        normalized = normalize_judgment(response)
        base.update(normalized)
        base["judge_error"] = None
        return base
    except Exception as exc:  # noqa: BLE001 - фиксируем сбой судьи в JSONL
        base.update(
            {
                "correctness": None,
                "answer_matches": None,
                "hallucinations": [],
                "logic_errors": [],
                "hallucination_free": False,
                "logically_sound": False,
                "verdict": "judge_error",
                "reasoning": "",
                "judge_error": f"{type(exc).__name__}: {exc}",
            }
        )
        return base


def judge_answers(
    tasks: Sequence[Task],
    answers_by_config: Mapping[str, Sequence[Mapping[str, Any]]],
    judge_model: Any,
    *,
    output_dir: str | Path | None = None,
    on_result: Callable[[str, dict[str, Any]], None] | None = None,
    workers: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Оценить ответы всех конфигураций и сохранить ``judgments_<config>.jsonl``.

    ``workers > 1`` оценивает ответы конфигурации параллельно в пуле потоков,
    сохраняя исходный порядок оценок и вызывая ``on_result`` из главного потока.
    """

    if int(workers) < 1:
        raise ValueError("workers должен быть >= 1")
    tasks_by_id = {task.id: task for task in tasks}
    results: dict[str, list[dict[str, Any]]] = {}
    for config_name, answers in answers_by_config.items():
        def evaluate(answer_record: Mapping[str, Any]) -> dict[str, Any]:
            task_id = str(answer_record.get("task_id", ""))
            task = tasks_by_id.get(task_id)
            if task is None:
                return {
                    "task_id": task_id,
                    "config": config_name,
                    "dry_run": bool(getattr(judge_model, "dry_run", False)),
                    "judge_model": str(getattr(judge_model, "model_name", type(judge_model).__name__)),
                    "correctness": None,
                    "answer_matches": None,
                    "hallucinations": [],
                    "logic_errors": [],
                    "hallucination_free": False,
                    "logically_sound": False,
                    "verdict": "judge_error",
                    "reasoning": "",
                    "judge_error": f"задание {task_id!r} отсутствует в датасете",
                }
            judgment = judge_one(task, str(answer_record.get("answer", "")), judge_model)
            judgment["config"] = config_name
            return judgment

        answers_list = list(answers)
        judgments: list[dict[str, Any]] = []
        if int(workers) <= 1 or len(answers_list) <= 1:
            for answer_record in answers_list:
                judgment = evaluate(answer_record)
                judgments.append(judgment)
                if on_result is not None:
                    on_result(config_name, judgment)
        else:
            ordered: list[dict[str, Any] | None] = [None] * len(answers_list)
            max_workers = min(int(workers), len(answers_list))
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f"judge-{config_name}") as pool:
                futures = {pool.submit(evaluate, record): index for index, record in enumerate(answers_list)}
                for future in as_completed(futures):
                    index = futures[future]
                    judgment = future.result()
                    ordered[index] = judgment
                    if on_result is not None:
                        on_result(config_name, judgment)
            judgments = [item for item in ordered if item is not None]
        results[config_name] = judgments
        if output_dir is not None:
            write_jsonl(Path(output_dir) / f"judgments_{config_name}.jsonl", judgments)
    return results


class DryRunJudge:
    """Заглушка судьи для dry-run: не обращается к серверу и не оценивает качество."""

    dry_run = True
    model_name = "dry-run-judge-stub"

    def __init__(self) -> None:
        self.calls = 0

    def chat_json(self, *, system: str, user: str, schema: dict[str, Any], name: str = "result") -> Any:
        self.calls += 1
        return {
            "correctness": 5,
            "answer_matches": True,
            "hallucinations": [],
            "logic_errors": [],
            "verdict": "correct",
            "reasoning": "DRY-RUN: заглушка судьи; реальная оценка старшей модели не выполнялась.",
        }
