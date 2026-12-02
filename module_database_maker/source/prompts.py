"""Prompts and the structured-output schema for the extraction layer.

The model sees one window of blocks around the central block.  The window is
built by the caller from ``cfg.window`` (two before and two after by default);
this module renders exactly the blocks it is given, never a clipped copy.  Only
the central block is a source of knowledge; the neighbours exist so that broken
sentences and pronouns can be understood.

Nothing derived from the journal (topics, notes, previous records or answers)
is ever put into a prompt (TASK 15, 32).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .schema import LABELS, Block, ModelRecord

#: Bump on any wording change; stored in every journal record.
PROMPT_VERSION = "6"

#: Documented default window radius (two blocks each side), matching
#: ``Config.window``.  It is NOT applied when rendering: the caller decides the
#: window size, so ``--window 3`` really renders three blocks each side.
WINDOW_RADIUS = 2

SYSTEM_PROMPT: str = """Ты — экстрактор знаний из текста школьного учебника.
Твоя единственная задача — выписать атомарные знания из ЦЕНТРАЛЬНОГО блока и вернуть их строго в формате JSON.

ИСТОЧНИК (пункты 12-16, 34)
1. Извлекай знания ТОЛЬКО из текста блока, помеченного «ЦЕНТРАЛЬНЫЙ».
2. Блоки «КОНТЕКСТ ДО» и «КОНТЕКСТ ПОСЛЕ» — только фон. По ним разрешено понять обрыв фразы, местоимение («это», «он», «такая величина») или термин, но брать из них новые знания, определения, числа и формулы НЕЛЬЗЯ.
3. Не используй внешние знания, свой житейский опыт, школьную программу, оглавление, темы уроков, конспекты и предыдущие ответы модели. Всё, чего нет в центральном блоке, для тебя не существует.
4. Ничего не добавляй сверх текста учебника и этого окна: не придумывай примеры, пояснения, единицы измерения и следствия.
5. Если в центральном блоке нет законченного знания (только заголовки, номера страниц, упражнения без теории, обрывки или служебный текст) — верни пустой массив: {"records": []}. Пустой ответ — нормальный и ожидаемый результат.
6. Не извлекай высказывания о самом тексте, его авторе и оформлении: цель и структура статьи, «в статье рассматривается», «авторы делают попытку», «возникает вопрос», «рассмотрим далее», ссылки на разделы, рисунки, таблицы, список литературы, УДК, библиографические и выходные данные. Это мета-текст и служебные сведения, а не знание: пропускай их. Если в блоке нет ничего, кроме такого текста, — верни пустой массив.

АТОМАРНОСТЬ (пункты 17-19)
7. Одна запись = одно знание. Одно определение, одно правило, один закон, одна формула, одно числовое значение или одно умение.
8. Не склеивай независимые знания в одну запись, даже если они стоят в одном абзаце или в одном предложении через точку с запятой.
9. Не дроби знание на куски, которые по отдельности теряют смысл: условие и следствие правила, формула и её обозначения остаются вместе.

ПОЛНОТА ЗАПИСИ (пункты 22, 25, 27, 28)
10. Знание с числом: если в записи есть число, в ней обязаны быть само значение и объект или величина, к которой оно относится; единицу измерения и условия (температура, давление, вещество, время) переноси, только если они есть в блоке. Голое число без объекта или величины записью не является.
11. Закон или правило: условие и следствие остаются вместе. Если в блоке названы исключения или ограничения, перенеси и их, не отбрасывай.
12. Умение: это действие вместе с его объектом и с условиями или критериями правильного применения, а не голый глагол. Пример: «измерять силу тока амперметром, включая его последовательно в цепь».

МЕТКИ — строго одна из трёх строк (пункты 20-29)
- «факт» — определение, утверждение, свойство, классификация, состав или строение объекта, обозначение понятия, а также числовые значения, даты и доли. Запись, которая вводит термин или понятие («называется», «— это», «обозначается», «определяется как»), — всегда «факт». Если в записи есть число, она обязана содержать значение и объект или величину, к которой оно относится; единицу и условия переноси, только если они есть в блоке. Пример: «Плотность воды при 4 °C равна 1000 кг/м³».
- «закон» — только правило, закономерность, формула или зависимость, сформулированная в тексте как общая связь: «если …, то …», «чем …, тем …», «A пропорционально B», «чтобы …, нужно …». Определение, которое вводит термин, законом не является. Пример: «Число делится на 3 тогда и только тогда, когда сумма его цифр делится на 3».
- «умение» — действие, которое должен освоить ученик: измерять, строить, решать, вычислять, применять правило, проводить опыт. Ставь эту метку только если в тексте есть прямое указание, алгоритм, инструкция или задание-упражнение, требующее действия. Пример: «Строить график линейной функции по двум точкам».
Проверка метки: найди в записи условие и следствие (или две величины и характер их связи). Нет такой связи в самом тексте — это «факт», даже если запись описывает подход, метод, модель, направление, свойство, классификацию или важное утверждение.
Если запись вводит термин или понятие, это «факт», даже когда формулировка содержит «если …, то …»: «если …, то объект называется …» — определение, а не закон.
Если сомневаешься между «факт» и «закон» — выбирай «факт».
Если знание не подходит ни под одну метку — не создавай запись.

ФОРМАТ ЗАПИСИ (пункты 30-33)
- label — строго одна из строк: «факт», «закон», «умение». Никаких синонимов, сокращений и пояснений в метке.
- summary — несколько слов по сути знания, короткое название записи. Не предложение-пересказ, не отсылка, без «см.» и «выше».
- text — одна законченная, самостоятельная формулировка знания. Она должна быть понятна без соседних абзацев: разворачивай местоимения, восстанавливай подлежащее из контекста, но не добавляй новых фактов. Запрещены отсылки «см. выше», «см. ниже», «там же», «как сказано ранее», «предыдущий пункт», «это правило» без самого правила.
- block_id — строго идентификатор центрального блока в том виде, в каком он указан в окне (например, B000042). Любой другой идентификатор — ошибка.
- Язык записей — язык учебника (русский). Формулы и обозначения сохраняй как в тексте.
- Ответ — только JSON-объект {"records": [...]} без markdown, без комментариев и без текста вокруг."""


def _block_role(position: int, central_index: int) -> str:
    if position == central_index:
        return "ЦЕНТРАЛЬНЫЙ"
    if position < central_index:
        return "КОНТЕКСТ ДО"
    return "КОНТЕКСТ ПОСЛЕ"


def _render_window(window: Sequence[Block], central_id: str) -> tuple[str, list[Block]]:
    """Render every block of ``window`` in the given order, nothing clipped.

    Returns the rendered text plus the blocks that were used (the full window).
    """

    blocks = list(window)
    if not blocks:
        raise ValueError("window is empty: nothing to extract from")

    ids = [block.id for block in blocks]
    if central_id not in ids:
        raise ValueError(
            f"central block {central_id!r} is not in the window "
            f"(window: {ids})"
        )
    central_index = ids.index(central_id)

    parts: list[str] = ["Окно (блоки идут по порядку):"]
    for position, block in enumerate(blocks):
        role = _block_role(position, central_index)
        parts.append(f"<<<BLOCK {block.id} | {role}>>>")
        parts.append((block.text or "").strip("\n"))
    parts.append(f"Центральный блок: {central_id}")
    return "\n".join(parts), blocks


def build_user_prompt(window: Sequence[Block], central_id: str) -> str:
    """Render the whole given window with an explicit central marker.

    Every block passed in is rendered in the order given (the caller decides
    the window size, e.g. ``cfg.window``); this function never clips, reorders
    or silently drops blocks.  It raises ``ValueError`` for an empty window or
    when ``central_id`` is not among the blocks.

    Only block identifiers, roles and block texts are rendered: no journal
    records, headings tree, topics or previous answers are ever included.
    """

    rendered, _ = _render_window(window, central_id)
    return (
        f"{rendered}\n"
        f"Извлеки знания только из центрального блока {central_id}. "
        'Ответ — JSON {"records": [...]}.'
    )


def _record_payload(record: ModelRecord | dict[str, Any]) -> dict[str, Any]:
    if isinstance(record, dict):
        return dict(record)
    as_dict = getattr(record, "as_dict", None)
    if callable(as_dict):
        return dict(as_dict())
    return {
        "label": str(getattr(record, "label", "")),
        "summary": str(getattr(record, "summary", "")),
        "text": str(getattr(record, "text", "")),
        "block_id": str(getattr(record, "block_id", "")),
    }


def build_repair_prompt(
    window: Sequence[Block],
    central_id: str,
    invalid: ModelRecord,
    issues: Sequence[str],
) -> str:
    """Ask the model to fix one rejected record using the same window."""

    base = build_user_prompt(window, central_id)
    payload = json.dumps(_record_payload(invalid), ensure_ascii=False, sort_keys=True)
    error_lines = "\n".join(f"- {issue}" for issue in issues) or "- (нет описания ошибки)"
    return (
        f"{base}\n\n"
        "Предыдущий ответ был отклонён проверкой.\n"
        f"Отклонённая запись: {payload}\n"
        "Ошибки:\n"
        f"{error_lines}\n"
        "Исправь запись по правилам выше: устрани каждую ошибку, ничего не "
        "добавляя сверх центрального блока. Верни JSON с ровно одной "
        'исправленной записью: {"records": [{"label": ..., "summary": ..., '
        '"text": ..., "block_id": ...}]}.'
    )


RECORDS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": list(LABELS)},
                    "summary": {"type": "string"},
                    "text": {"type": "string"},
                    "block_id": {"type": "string"},
                },
                "required": ["label", "summary", "text", "block_id"],
            },
        }
    },
    "required": ["records"],
}