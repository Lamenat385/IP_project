"""Tab 2 backend: PDF cleanup (module_pdf2md) and journal creation (module_database_maker)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .paths import (
    DEFAULT_DM_DATA,
    DEFAULT_DM_INPUT,
    DEFAULT_LLM_URL,
    DEFAULT_PDF2MD_CACHE,
    DEFAULT_PDF2MD_DOCS,
    DEFAULT_PDF2MD_OUTPUT,
    DEFAULT_SEARCHER_DOWNLOADS,
    MODULE_DB_MAKER,
    MODULE_PDF2MD,
    display_path,
    file_info,
    iso_mtime,
    list_files,
    module_python,
    resolve_optional_path,
    resolve_path,
)
from .validation import (
    SettingsError,
    to_bool,
    to_choice,
    to_float,
    to_int,
    to_list,
    to_text,
)

# --------------------------------------------------------------------------- #
# cleanup (docconvert) settings
# --------------------------------------------------------------------------- #
CLEANUP_DEFAULTS: dict[str, Any] = {
    "inputs": [str(DEFAULT_PDF2MD_DOCS)],
    "output": str(DEFAULT_PDF2MD_OUTPUT),
    "format": "md",
    "recursive": False,
    "split": False,
    "title": "",
    "ocr": "auto",
    "ocr_engine": "auto",
    "ocr_lang": "",
    "tables": True,
    "device": "auto",
    "formulas": True,
    "pages": "",
    "cache_dir": str(DEFAULT_PDF2MD_CACHE),
    "clean": True,
    "keep_headers_footers": False,
    "keep_repeated_lines": False,
    "drop_toc": False,
    "dehyphenate": True,
    "keep_page_numbers": False,
    "keep_noise": False,
    "keep_references": False,
    "collapse_whitespace": True,
    "fix_symbols": True,
    "sanitize_formulas": True,
    "verbosity": "normal",
}

_OCR_MODES = ["auto", "always", "never"]
_OCR_ENGINES = ["auto", "rapidocr", "easyocr", "tesseract"]
_DEVICES = ["auto", "cpu", "cuda"]
_VERBOSITY = ["normal", "verbose", "quiet"]
_PAGES_RE = re.compile(r"^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$")


def cleanup_schema() -> dict[str, Any]:
    return {
        "scope": "cleanup",
        "title": "Очистка PDF → Markdown (module_pdf2md)",
        "description": (
            "docling-конвертация PDF с OCR/формулами и двухэтапной очисткой "
            "(колонтитулы, оглавление, переносы, мусор, LaTeX)."
        ),
        "defaults": dict(CLEANUP_DEFAULTS),
        "groups": [
            {
                "id": "io",
                "title": "Вход и выход",
                "fields": [
                    {
                        "key": "inputs",
                        "label": "PDF-файлы и/или папки",
                        "type": "list",
                        "rows": 3,
                        "placeholder": "C:\\...\\module_pdf2md\\docs",
                        "help": "Один путь в строке. Папки раскрываются в PDF; --recursive включает подпапки.",
                    },
                    {
                        "key": "output",
                        "label": "Выходной файл",
                        "type": "path",
                        "help": "Итоговый очищенный .md/.txt (в режиме «Очистка → Журнал» он станет входом журнала).",
                    },
                    {
                        "key": "format",
                        "label": "Формат",
                        "type": "select",
                        "options": [
                            {"value": "md", "label": "Markdown (.md)"},
                            {"value": "txt", "label": "Текст (.txt)"},
                        ],
                    },
                    {"key": "recursive", "label": "Рекурсивно по папкам", "type": "bool", "advanced": True},
                    {
                        "key": "split",
                        "label": "Дополнительно сохранить по файлу на документ",
                        "advanced": True,
                        "type": "bool",
                        "help": "Рядом с выходным файлом появятся <имя>.md/.txt.",
                    },
                    {"key": "title", "label": "Заголовок итогового файла", "type": "text", "placeholder": "необязательно", "advanced": True},
                ],
            },
            {
                "id": "extraction",
                "title": "OCR и извлечение",
                "fields": [
                    {
                        "key": "ocr",
                        "label": "Режим OCR",
                        "type": "select",
                        "options": [
                            {"value": "auto", "label": "auto — как в docling"},
                            {"value": "always", "label": "always — полностраничный OCR"},
                            {"value": "never", "label": "never — без OCR"},
                        ],
                    },
                    {
                        "key": "ocr_engine",
                        "label": "Движок OCR",
                        "advanced": True,
                        "type": "select",
                        "options": [{"value": value, "label": value} for value in _OCR_ENGINES],
                    },
                    {
                        "key": "ocr_lang",
                        "label": "Языки OCR",
                        "advanced": True,
                        "type": "text",
                        "placeholder": "ru, en",
                        "help": "Через запятую или пробел: ru, en (для easyocr/tesseract) или cyrillic (rapidocr).",
                    },
                    {"key": "tables", "label": "Распознавать таблицы", "type": "bool", "advanced": True},
                    {
                        "key": "device",
                        "label": "Устройство",
                        "advanced": True,
                        "type": "select",
                        "help": "auto — CUDA при наличии; при нехватке видеопамяти выберите cpu.",
                        "options": [{"value": value, "label": value} for value in _DEVICES],
                    },
                    {
                        "key": "formulas",
                        "label": "Распознавать формулы (LaTeX)",
                        "type": "bool",
                        "help": "Главный источник времени выполнения; отключение ускоряет конвертацию.",
                    },
                    {
                        "key": "pages",
                        "label": "Диапазон страниц",
                        "advanced": True,
                        "type": "text",
                        "placeholder": "1-20 или 5",
                        "help": "Пусто — все страницы.",
                    },
                    {
                        "key": "cache_dir",
                        "label": "Папка кэша docling",
                        "advanced": True,
                        "type": "path",
                        "nullable": True,
                        "placeholder": "пусто — без кэша",
                    },
                ],
            },
            {
                "id": "cleanup",
                "title": "Правила очистки",
                "fields": [
                    {
                        "key": "clean",
                        "label": "Применять очистку",
                        "type": "bool",
                        "help": "Выкл. = --no-clean (отключает все правила очистки).",
                    },
                    {"key": "keep_headers_footers", "advanced": True, "label": "Оставлять колонтитулы", "type": "bool"},
                    {"key": "keep_repeated_lines", "advanced": True, "label": "Оставлять повторяющиеся строки", "type": "bool"},
                    {"key": "drop_toc", "advanced": True, "label": "Удалять оглавление (TOC)", "type": "bool"},
                    {"key": "dehyphenate", "advanced": True, "label": "Склеивать переносы слов", "type": "bool"},
                    {"key": "keep_page_numbers", "advanced": True, "label": "Оставлять номера страниц", "type": "bool"},
                    {"key": "keep_noise", "advanced": True, "label": "Оставлять строки-шум", "type": "bool"},
                    {"key": "keep_references", "advanced": True, "label": "Оставлять список литературы", "type": "bool"},
                    {"key": "collapse_whitespace", "advanced": True, "label": "Схлопывать пробелы и пустые строки", "type": "bool"},
                    {"key": "fix_symbols", "advanced": True, "label": "Чинить символы (≠, ′, «» и HTML-сущности)", "type": "bool"},
                    {"key": "sanitize_formulas", "advanced": True, "label": "Чистить LaTeX-формулы", "type": "bool"},
                ],
            },
            {
                "id": "misc",
                "title": "Логи",
                "advanced": True,
                "fields": [
                    {
                        "key": "verbosity",
                        "label": "Подробность",
                        "type": "select",
                        "options": [
                            {"value": "normal", "label": "обычная"},
                            {"value": "verbose", "label": "verbose (-v)"},
                            {"value": "quiet", "label": "quiet (-q)"},
                        ],
                    },
                ],
            },
        ],
        "presets": [
            {
                "id": "standard",
                "label": "Рекомендуемый",
                "description": "Значения docconvert по умолчанию + кэш docling.",
                "values": {},
            },
            {
                "id": "fast",
                "label": "Быстро (без формул и таблиц)",
                "description": "Отключает распознавание формул и таблиц — заметно быстрее.",
                "values": {"formulas": False, "tables": False},
            },
            {
                "id": "scans",
                "label": "Сканы (OCR always)",
                "description": "Полностраничный OCR; языки ru, en (при необходимости выберите easyocr).",
                "values": {"ocr": "always", "ocr_lang": "ru, en", "formulas": False},
            },
            {
                "id": "raw",
                "label": "Без очистки",
                "description": "Только конвертация: --no-clean.",
                "values": {"clean": False},
            },
        ],
    }


def cleanup_default_settings() -> dict[str, Any]:
    return {**CLEANUP_DEFAULTS, "inputs": list(CLEANUP_DEFAULTS["inputs"])}


def normalize_cleanup_settings(
    raw: dict[str, Any] | None, *, check_paths: bool = False
) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise SettingsError("настройки очистки должны быть объектом")
    merged = cleanup_default_settings()
    merged.update(raw)
    raw_inputs = to_list(merged.get("inputs"), "Входные PDF")
    if not raw_inputs:
        raise SettingsError("укажите хотя бы один PDF-файл или папку для очистки")
    inputs = [str(resolve_path(item, base_dir=MODULE_PDF2MD)) for item in raw_inputs]
    if check_paths:
        for item in inputs:
            if not Path(item).exists():
                raise SettingsError(f"входной путь не найден: {item}")

    fmt = to_choice(merged.get("format"), "Формат", ("md", "txt"))
    output_raw = merged.get("output")
    if not output_raw:
        output_raw = str(DEFAULT_PDF2MD_OUTPUT.with_suffix(f".{fmt}"))
    output = str(resolve_path(output_raw, base_dir=MODULE_PDF2MD))

    pages = to_text(merged.get("pages"), "Диапазон страниц")
    start_page: int | None = None
    end_page: int | None = None
    if pages:
        match = _PAGES_RE.match(pages)
        if not match:
            raise SettingsError("диапазон страниц должен быть вида «1-20» или «5»")
        start_page = int(match.group(1))
        end_page = int(match.group(2) or match.group(1))
        if start_page < 1 or end_page < 1:
            raise SettingsError("номера страниц должны быть >= 1")
        if end_page < start_page:
            raise SettingsError("конец диапазона страниц должен быть >= начала")
        pages = f"{start_page}-{end_page}" if match.group(2) else str(start_page)

    cache_dir = resolve_optional_path(merged.get("cache_dir"), base_dir=MODULE_PDF2MD)
    settings: dict[str, Any] = {
        "inputs": inputs,
        "output": output,
        "format": fmt,
        "recursive": to_bool(merged.get("recursive"), "Рекурсивно"),
        "split": to_bool(merged.get("split"), "Сохранять по файлу"),
        "title": to_text(merged.get("title"), "Заголовок"),
        "ocr": to_choice(merged.get("ocr"), "Режим OCR", _OCR_MODES),
        "ocr_engine": to_choice(merged.get("ocr_engine"), "Движок OCR", _OCR_ENGINES),
        "ocr_lang": to_text(merged.get("ocr_lang"), "Языки OCR"),
        "tables": to_bool(merged.get("tables"), "Таблицы"),
        "device": to_choice(merged.get("device"), "Устройство", _DEVICES),
        "formulas": to_bool(merged.get("formulas"), "Формулы"),
        "pages": pages,
        "cache_dir": str(cache_dir) if cache_dir else "",
        "clean": to_bool(merged.get("clean"), "Очистка"),
        "keep_headers_footers": to_bool(merged.get("keep_headers_footers"), "Колонтитулы"),
        "keep_repeated_lines": to_bool(merged.get("keep_repeated_lines"), "Повторяющиеся строки"),
        "drop_toc": to_bool(merged.get("drop_toc"), "Удалять оглавление"),
        "dehyphenate": to_bool(merged.get("dehyphenate"), "Склеивать переносы"),
        "keep_page_numbers": to_bool(merged.get("keep_page_numbers"), "Номера страниц"),
        "keep_noise": to_bool(merged.get("keep_noise"), "Строки-шум"),
        "keep_references": to_bool(merged.get("keep_references"), "Список литературы"),
        "collapse_whitespace": to_bool(merged.get("collapse_whitespace"), "Схлопывать пробелы"),
        "fix_symbols": to_bool(merged.get("fix_symbols"), "Чинить символы"),
        "sanitize_formulas": to_bool(merged.get("sanitize_formulas"), "Чистить формулы"),
        "verbosity": to_choice(merged.get("verbosity"), "Подробность", _VERBOSITY),
    }
    return settings


def build_cleanup_command(
    settings: dict[str, Any], *, check_paths: bool = True, python: str | None = None
) -> dict[str, Any]:
    values = normalize_cleanup_settings(settings, check_paths=check_paths)
    interpreter = python or module_python(MODULE_PDF2MD)
    argv: list[str] = [interpreter, "-m", "docconvert", *values["inputs"]]
    argv += ["-o", values["output"], "--format", values["format"]]
    if values["recursive"]:
        argv.append("--recursive")
    if values["split"]:
        argv.append("--split")
    if values["title"]:
        argv += ["--title", values["title"]]
    argv += ["--ocr", values["ocr"], "--ocr-engine", values["ocr_engine"]]
    for lang in re.split(r"[\s,]+", values["ocr_lang"]):
        if lang.strip():
            argv += ["--ocr-lang", lang.strip()]
    if not values["tables"]:
        argv.append("--no-tables")
    argv += ["--device", values["device"]]
    if not values["formulas"]:
        argv.append("--no-formulas")
    if values["pages"]:
        argv += ["--pages", values["pages"]]
    if values["cache_dir"]:
        argv += ["--cache-dir", values["cache_dir"]]
    if not values["clean"]:
        argv.append("--no-clean")
    else:
        if values["keep_headers_footers"]:
            argv.append("--keep-headers-footers")
        if values["keep_repeated_lines"]:
            argv.append("--keep-repeated-lines")
        if values["drop_toc"]:
            argv.append("--drop-toc")
        if not values["dehyphenate"]:
            argv.append("--no-dehyphenate")
        if values["keep_page_numbers"]:
            argv.append("--keep-page-numbers")
        if values["keep_noise"]:
            argv.append("--keep-noise")
        if values["keep_references"]:
            argv.append("--keep-references")
        if not values["collapse_whitespace"]:
            argv.append("--no-collapse")
        if not values["fix_symbols"]:
            argv.append("--no-fix-symbols")
        if not values["sanitize_formulas"]:
            argv.append("--no-sanitize-formulas")
    if values["verbosity"] == "verbose":
        argv.append("-v")
    elif values["verbosity"] == "quiet":
        argv.append("-q")
    return {
        "name": "module_pdf2md: очистка PDF",
        "argv": argv,
        "cwd": str(MODULE_PDF2MD),
        "env": {"PYTHONPATH": str(MODULE_PDF2MD / "source")},
        "settings": values,
    }


# --------------------------------------------------------------------------- #
# journal (module_database_maker run.py) settings
# --------------------------------------------------------------------------- #
JOURNAL_DEFAULTS: dict[str, Any] = {
    "inputs": [str(DEFAULT_DM_INPUT)],
    "data_dir": str(DEFAULT_DM_DATA),
    "recursive": False,
    "blocks_file": "",
    "journal_file": "",
    "state_file": "",
    "log_dir": "",
    "llm_url": DEFAULT_LLM_URL,
    "model": "",
    "target_tokens": 1000,
    "min_block_tokens": 600,
    "max_block_tokens": 1400,
    "chars_per_token": 3.3,
    "window": 2,
    "num_predict": 3072,
    "temperature": 0.0,
    "seed": 42,
    "think": False,
    "request_timeout": 300.0,
    "retries": 2,
    "repair_attempts": 1,
    "grounding_min": 0.30,
    "verify_grounding": True,
    "max_summary_chars": 200,
    "min_text_chars": 20,
    "empty_streak_warn": 5,
    "resume": False,
    "force": False,
    "rebuild_blocks": False,
    "retry_failed": False,
    "limit": None,
    "dry_run": False,
    "log_level": "INFO",
}

_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]


def journal_schema() -> dict[str, Any]:
    return {
        "scope": "journal",
        "title": "Формирование журнала (module_database_maker)",
        "description": (
            "Разбиение очищенного текста на блоки и извлечение атомарных записей "
            "(факт/закон/умение) локальной LLM в append-only journal.jsonl."
        ),
        "defaults": {**JOURNAL_DEFAULTS, "inputs": list(JOURNAL_DEFAULTS["inputs"])},
        "groups": [
            {
                "id": "paths",
                "title": "Вход и данные",
                "fields": [
                    {
                        "key": "inputs",
                        "label": "Входные .md/.txt (файлы или папки)",
                        "type": "list",
                        "rows": 3,
                        "help": "Один путь в строке. В режиме «Очистка → Журнал» сюда автоматически подставляется выход очистки.",
                    },
                    {
                        "key": "data_dir",
                        "label": "Рабочая папка (data-dir)",
                        "type": "path",
                        "help": "Здесь лежат blocks.json, journal.jsonl, state.json и logs/ (если не переопределены ниже).",
                    },
                    {"key": "recursive", "label": "Рекурсивно по папкам", "type": "bool", "advanced": True},
                ],
            },
            {
                "id": "model",
                "title": "Модель",
                "fields": [
                    {"key": "llm_url", "label": "URL llama.cpp", "type": "text", "placeholder": DEFAULT_LLM_URL},
                    {
                        "key": "model",
                        "label": "ID модели",
                        "type": "text",
                        "placeholder": "пусто — первая из /v1/models",
                    },
                ],
            },
            {
                "id": "blocks",
                "title": "Блоки текста",
                "advanced": True,
                "fields": [
                    {"key": "target_tokens", "label": "Целевой размер блока", "type": "int", "min": 100, "unit": "токенов"},
                    {"key": "min_block_tokens", "label": "Мин. размер блока", "type": "int", "min": 1, "unit": "токенов"},
                    {"key": "max_block_tokens", "label": "Макс. размер блока", "type": "int", "min": 1, "unit": "токенов"},
                    {"key": "chars_per_token", "label": "Символов на токен", "type": "float", "min": 0.1, "step": 0.1},
                    {
                        "key": "window",
                        "label": "Окно соседних блоков",
                        "type": "int",
                        "min": 1,
                        "help": "Сколько блоков с каждой стороны видит модель при извлечении.",
                    },
                ],
            },
            {
                "id": "generation",
                "title": "Генерация",
                "advanced": True,
                "fields": [
                    {"key": "num_predict", "label": "Лимит токенов ответа", "type": "int", "min": 64, "unit": "токенов"},
                    {"key": "temperature", "label": "Temperature", "type": "float", "min": 0, "max": 2, "step": 0.1},
                    {"key": "seed", "label": "Seed", "type": "int"},
                    {"key": "think", "label": "Think (рассуждения вслух)", "type": "bool"},
                    {"key": "request_timeout", "label": "Таймаут запроса", "type": "float", "min": 1, "step": 5, "unit": "с"},
                    {"key": "retries", "label": "Повторы запроса", "type": "int", "min": 0},
                    {"key": "repair_attempts", "label": "Попытки починки ответа", "type": "int", "min": 0},
                ],
            },
            {
                "id": "validation",
                "title": "Валидация и grounding",
                "advanced": True,
                "fields": [
                    {
                        "key": "grounding_min",
                        "label": "Мин. покрытие grounding",
                        "type": "float",
                        "min": 0,
                        "max": 1,
                        "step": 0.05,
                        "help": "Минимальная доля значимых слов записи, встречающаяся в тексте блока.",
                    },
                    {"key": "verify_grounding", "label": "Проверять grounding", "type": "bool"},
                    {"key": "max_summary_chars", "label": "Макс. длина сводки", "type": "int", "min": 20, "unit": "симв."},
                    {"key": "min_text_chars", "label": "Мин. длина текста", "type": "int", "min": 1, "unit": "симв."},
                    {"key": "empty_streak_warn", "label": "Предупреждать после N пустых блоков", "type": "int", "min": 0},
                ],
            },
            {
                "id": "mode",
                "title": "Режим запуска",
                "fields": [
                    {
                        "key": "resume",
                        "label": "Продолжить существующий запуск (--resume)",
                        "advanced": True,
                        "type": "bool",
                        "help": "Требует совпадения модели, версии промпта, входов и параметров нарезки/grounding.",
                    },
                    {
                        "key": "force",
                        "label": "Перезапустить с бэкапом (--force)",
                        "advanced": True,
                        "type": "bool",
                        "help": "Старые journal/state копируются в data/backup_<ts>/.",
                    },
                    {"key": "rebuild_blocks", "advanced": True, "label": "Пересобрать blocks.json", "type": "bool"},
                    {"key": "retry_failed", "advanced": True, "label": "Повторить упавшие блоки", "type": "bool"},
                    {
                        "key": "limit",
                        "label": "Лимит блоков",
                        "type": "int",
                        "min": 1,
                        "nullable": True,
                        "advanced": True,
                        "placeholder": "без ограничения",
                    },
                    {
                        "key": "dry_run",
                        "label": "Dry-run (только нарезка блоков, без модели)",
                        "type": "bool",
                    },
                    {
                        "key": "log_level",
                        "label": "Уровень логирования",
                        "type": "select",
                        "advanced": True,
                        "options": [{"value": value, "label": value} for value in _LOG_LEVELS],
                    },
                ],
            },
            {
                "id": "override_paths",
                "title": "Переопределение путей (необязательно)",
                "advanced": True,
                "fields": [
                    {"key": "blocks_file", "label": "blocks.json", "type": "path", "nullable": True, "placeholder": "data_dir/blocks.json"},
                    {"key": "journal_file", "label": "journal.jsonl", "type": "path", "nullable": True, "placeholder": "data_dir/journal.jsonl"},
                    {"key": "state_file", "label": "state.json", "type": "path", "nullable": True, "placeholder": "data_dir/state.json"},
                    {"key": "log_dir", "label": "Папка логов", "type": "path", "nullable": True, "placeholder": "data_dir/logs"},
                ],
            },
        ],
        "presets": [
            {
                "id": "standard",
                "label": "Стандарт",
                "description": "Значения по умолчанию module_database_maker.",
                "values": {},
            },
            {
                "id": "blocks_only",
                "label": "Только нарезка блоков (dry-run)",
                "description": "Строит blocks.json без вызовов модели и журнала.",
                "values": {"dry_run": True, "rebuild_blocks": True},
            },
            {
                "id": "draft",
                "label": "Черновик (5 блоков)",
                "description": "Обработать только первые 5 блоков, перезапуск с бэкапом.",
                "values": {"limit": 5, "force": True},
            },
            {
                "id": "dense",
                "label": "Плотные тексты",
                "description": "Больше лимит ответа модели и попыток починки.",
                "values": {"num_predict": 8192, "repair_attempts": 2},
            },
        ],
    }


def journal_default_settings() -> dict[str, Any]:
    return {**JOURNAL_DEFAULTS, "inputs": list(JOURNAL_DEFAULTS["inputs"])}


def normalize_journal_settings(
    raw: dict[str, Any] | None, *, check_paths: bool = False
) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise SettingsError("настройки журнала должны быть объектом")
    merged = journal_default_settings()
    merged.update(raw)
    raw_inputs = to_list(merged.get("inputs"), "Входные тексты")
    if not raw_inputs:
        raise SettingsError("укажите хотя бы один .md/.txt файл или папку для журнала")
    inputs = [str(resolve_path(item, base_dir=MODULE_DB_MAKER)) for item in raw_inputs]
    if check_paths:
        for item in inputs:
            if not Path(item).exists():
                raise SettingsError(f"входной путь не найден: {item}")
    data_dir = str(resolve_path(merged.get("data_dir"), base_dir=MODULE_DB_MAKER))

    def optional_path(key: str) -> str:
        path = resolve_optional_path(merged.get(key), base_dir=MODULE_DB_MAKER)
        return str(path) if path else ""

    settings: dict[str, Any] = {
        "inputs": inputs,
        "data_dir": data_dir,
        "recursive": to_bool(merged.get("recursive"), "Рекурсивно"),
        "blocks_file": optional_path("blocks_file"),
        "journal_file": optional_path("journal_file"),
        "state_file": optional_path("state_file"),
        "log_dir": optional_path("log_dir"),
        "llm_url": to_text(merged.get("llm_url"), "URL llama.cpp", allow_empty=False).rstrip("/"),
        "model": to_text(merged.get("model"), "ID модели"),
        "target_tokens": to_int(merged.get("target_tokens"), "Целевой размер блока", minimum=100),
        "min_block_tokens": to_int(merged.get("min_block_tokens"), "Мин. размер блока", minimum=1),
        "max_block_tokens": to_int(merged.get("max_block_tokens"), "Макс. размер блока", minimum=1),
        "chars_per_token": to_float(merged.get("chars_per_token"), "Символов на токен", minimum=0.01),
        "window": to_int(merged.get("window"), "Окно блоков", minimum=1),
        "num_predict": to_int(merged.get("num_predict"), "Лимит токенов ответа", minimum=1),
        "temperature": to_float(merged.get("temperature"), "Temperature", minimum=0, maximum=2),
        "seed": to_int(merged.get("seed"), "Seed"),
        "think": to_bool(merged.get("think"), "Think"),
        "request_timeout": to_float(merged.get("request_timeout"), "Таймаут запроса", minimum=1),
        "retries": to_int(merged.get("retries"), "Повторы запроса", minimum=0),
        "repair_attempts": to_int(merged.get("repair_attempts"), "Попытки починки", minimum=0),
        "grounding_min": to_float(merged.get("grounding_min"), "Мин. покрытие grounding", minimum=0, maximum=1),
        "verify_grounding": to_bool(merged.get("verify_grounding"), "Проверка grounding"),
        "max_summary_chars": to_int(merged.get("max_summary_chars"), "Макс. длина сводки", minimum=1),
        "min_text_chars": to_int(merged.get("min_text_chars"), "Мин. длина текста", minimum=0),
        "empty_streak_warn": to_int(merged.get("empty_streak_warn"), "Пустые блоки", minimum=0),
        "resume": to_bool(merged.get("resume"), "Resume"),
        "force": to_bool(merged.get("force"), "Force"),
        "rebuild_blocks": to_bool(merged.get("rebuild_blocks"), "Пересобрать blocks.json"),
        "retry_failed": to_bool(merged.get("retry_failed"), "Повторить упавшие блоки"),
        "limit": to_int(merged.get("limit"), "Лимит блоков", minimum=1, nullable=True),
        "dry_run": to_bool(merged.get("dry_run"), "Dry-run"),
        "log_level": to_choice(merged.get("log_level"), "Уровень логирования", _LOG_LEVELS),
    }
    if not (settings["min_block_tokens"] <= settings["target_tokens"] <= settings["max_block_tokens"]):
        raise SettingsError(
            "размеры блоков должны удовлетворять: мин <= целевой <= макс"
        )
    return settings


def build_journal_command(
    settings: dict[str, Any],
    *,
    override_inputs: list[str] | None = None,
    check_paths: bool = True,
    python: str | None = None,
) -> dict[str, Any]:
    values = normalize_journal_settings(settings, check_paths=check_paths)
    if override_inputs is not None:
        new_inputs = [str(resolve_path(item, base_dir=MODULE_DB_MAKER)) for item in override_inputs]
        if check_paths:
            for item in new_inputs:
                if not Path(item).exists():
                    raise SettingsError(f"входной путь журнала не найден: {item}")
        values["inputs"] = new_inputs
    interpreter = python or module_python(MODULE_DB_MAKER)
    argv: list[str] = [interpreter, "run.py"]
    for input_path in values["inputs"]:
        argv += ["--input", input_path]
    if values["recursive"]:
        argv.append("--recursive")
    argv += ["--data-dir", values["data_dir"]]
    if values["blocks_file"]:
        argv += ["--blocks-file", values["blocks_file"]]
    if values["journal_file"]:
        argv += ["--journal", values["journal_file"]]
    if values["state_file"]:
        argv += ["--state-file", values["state_file"]]
    if values["log_dir"]:
        argv += ["--log-dir", values["log_dir"]]
    if values["model"]:
        argv += ["--model", values["model"]]
    argv += ["--llm-url", values["llm_url"]]
    argv += ["--target-tokens", str(values["target_tokens"])]
    argv += ["--min-block-tokens", str(values["min_block_tokens"])]
    argv += ["--max-block-tokens", str(values["max_block_tokens"])]
    argv += ["--chars-per-token", f"{values['chars_per_token']:g}"]
    argv += ["--window", str(values["window"])]
    argv += ["--num-predict", str(values["num_predict"])]
    argv += ["--temperature", f"{values['temperature']:g}"]
    argv += ["--seed", str(values["seed"])]
    if values["think"]:
        argv.append("--think")
    argv += ["--request-timeout", f"{values['request_timeout']:g}"]
    argv += ["--retries", str(values["retries"])]
    argv += ["--repair-attempts", str(values["repair_attempts"])]
    argv += ["--grounding-min", f"{values['grounding_min']:g}"]
    argv.append("--verify-grounding" if values["verify_grounding"] else "--no-verify-grounding")
    argv += ["--max-summary-chars", str(values["max_summary_chars"])]
    argv += ["--min-text-chars", str(values["min_text_chars"])]
    argv += ["--empty-streak-warn", str(values["empty_streak_warn"])]
    if values["resume"]:
        argv.append("--resume")
    if values["force"]:
        argv.append("--force")
    if values["rebuild_blocks"]:
        argv.append("--rebuild-blocks")
    if values["retry_failed"]:
        argv.append("--retry-failed")
    if values["limit"] is not None:
        argv += ["--limit", str(values["limit"])]
    if values["dry_run"]:
        argv.append("--dry-run")
    argv += ["--log-level", values["log_level"]]
    return {
        "name": "module_database_maker: журнал",
        "argv": argv,
        "cwd": str(MODULE_DB_MAKER),
        "env": {},
        "settings": values,
    }


# --------------------------------------------------------------------------- #
# Journal overview / state
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[_\W]+", re.UNICODE)


def _dedup_key(text: str, label: str) -> str:
    normalized = _TOKEN_RE.sub(" ", (text or "").casefold().replace("ё", "е"))
    return " ".join(normalized.split()) + "\x1f" + label


def journal_paths(
    data_dir_value: Any = None,
    journal_value: Any = None,
    state_value: Any = None,
    blocks_value: Any = None,
) -> dict[str, Path]:
    data_dir = (
        resolve_path(data_dir_value, base_dir=MODULE_DB_MAKER)
        if data_dir_value
        else DEFAULT_DM_DATA
    )
    journal = (
        resolve_path(journal_value, base_dir=MODULE_DB_MAKER)
        if journal_value
        else data_dir / "journal.jsonl"
    )
    state = (
        resolve_path(state_value, base_dir=MODULE_DB_MAKER)
        if state_value
        else data_dir / "state.json"
    )
    blocks = (
        resolve_path(blocks_value, base_dir=MODULE_DB_MAKER)
        if blocks_value
        else data_dir / "blocks.json"
    )
    return {"data_dir": data_dir, "journal": journal, "state": state, "blocks": blocks}


def journal_overview(
    *,
    data_dir: str | None = None,
    journal: str | None = None,
    state: str | None = None,
    blocks: str | None = None,
) -> dict[str, Any]:
    paths = journal_paths(data_dir, journal, state, blocks)
    journal_path = paths["journal"]
    labels = {"факт": 0, "закон": 0, "умение": 0}
    total = 0
    malformed = 0
    unique_keys: set[str] = set()
    docs: dict[str, int] = {}
    blocks_seen: set[str] = set()
    recent: list[dict[str, Any]] = []
    created_min = ""
    created_max = ""
    total_chars = 0
    if journal_path.exists() and journal_path.is_file():
        try:
            with journal_path.open("r", encoding="utf-8", errors="replace") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        malformed += 1
                        continue
                    if not isinstance(item, dict):
                        malformed += 1
                        continue
                    total += 1
                    label = str(item.get("label") or "")
                    labels[label] = labels.get(label, 0) + 1
                    summary = str(item.get("summary") or "")
                    text = str(item.get("text") or "")
                    total_chars += len(text)
                    unique_keys.add(_dedup_key(text, label))
                    block_id = str(item.get("block_id") or "")
                    if block_id:
                        blocks_seen.add(block_id)
                    position = item.get("position") if isinstance(item.get("position"), dict) else {}
                    doc = str(position.get("doc") or "")
                    if doc:
                        docs[doc] = docs.get(doc, 0) + 1
                    created = str(item.get("created_at") or "")
                    if created:
                        created_min = created if not created_min else min(created_min, created)
                        created_max = created if not created_max else max(created_max, created)
                    recent.append(
                        {
                            "id": str(item.get("id") or ""),
                            "label": label,
                            "summary": summary[:160],
                            "doc": doc,
                            "block_id": block_id,
                        }
                    )
                    if len(recent) > 8:
                        recent.pop(0)
        except OSError:
            pass

    state_payload: dict[str, Any] | None = None
    state_path = paths["state"]
    if state_path.exists() and state_path.is_file():
        try:
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw_state, dict):
                state_payload = raw_state
        except (OSError, ValueError):
            state_payload = None

    blocks_summary: dict[str, Any] | None = None
    blocks_path = paths["blocks"]
    if blocks_path.exists() and blocks_path.is_file():
        try:
            raw_blocks = json.loads(blocks_path.read_text(encoding="utf-8"))
            if isinstance(raw_blocks, dict):
                doc_list = raw_blocks.get("documents") or []
                block_list = raw_blocks.get("blocks") or []
                blocks_summary = {
                    "version": raw_blocks.get("version"),
                    "created_at": raw_blocks.get("created_at"),
                    "input_sha256": raw_blocks.get("input_sha256"),
                    "documents": len(doc_list) if isinstance(doc_list, list) else 0,
                    "document_names": [
                        str(doc.get("name") or doc.get("path") or "")
                        for doc in (doc_list if isinstance(doc_list, list) else [])
                    ][:10],
                    "blocks": len(block_list) if isinstance(block_list, list) else 0,
                    "options": raw_blocks.get("options"),
                    "input_paths": raw_blocks.get("input_paths"),
                }
        except (OSError, ValueError):
            blocks_summary = None

    state_summary: dict[str, Any] | None = None
    if state_payload is not None:
        state_summary = {
            "run_id": state_payload.get("run_id"),
            "model": state_payload.get("model"),
            "prompt_version": state_payload.get("prompt_version"),
            "processed": state_payload.get("processed"),
            "records": state_payload.get("records"),
            "last_block_id": state_payload.get("last_block_id"),
            "next_index": state_payload.get("next_index"),
            "failed_blocks": len(state_payload.get("failed_blocks") or []),
            "finished": bool(state_payload.get("finished", False)),
            "started_at": state_payload.get("started_at"),
            "updated_at": state_payload.get("updated_at"),
            "options": state_payload.get("options"),
        }

    journal_info = file_info(journal_path)
    return {
        "paths": {
            "data_dir": str(paths["data_dir"]),
            "data_dir_display": display_path(paths["data_dir"]),
            "journal": str(journal_path),
            "journal_display": display_path(journal_path),
            "state": str(state_path),
            "blocks": str(blocks_path),
        },
        "journal": {
            "exists": journal_info["exists"],
            "size": journal_info["size"],
            "mtime": journal_info["mtime"],
            "records": total,
            "unique": len(unique_keys),
            "duplicates": max(0, total - len(unique_keys)),
            "malformed": malformed,
            "labels": labels,
            "docs": len(docs),
            "blocks_used": len(blocks_seen),
            "total_chars": total_chars,
            "created_min": created_min,
            "created_max": created_max,
            "by_doc": sorted(
                ({"doc": name, "records": count} for name, count in docs.items()),
                key=lambda item: (-item["records"], item["doc"]),
            ),
            "recent": recent,
        },
        "state": state_summary,
        "blocks": blocks_summary,
        "warnings": _journal_warnings(journal_info["exists"], total, state_summary),
    }


def _journal_warnings(exists: bool, records: int, state: dict[str, Any] | None) -> list[str]:
    warnings: list[str] = []
    if state is not None and not state.get("finished", False):
        warnings.append(
            "Найден незавершённый запуск (state.finished=false) — используйте --resume или --force."
        )
    if exists and records > 0 and state is None:
        warnings.append(
            "Журнал уже существует, а state.json отсутствует — без --force новый запуск будет отклонён."
        )
    if (exists and records > 0) and state is not None and state.get("finished", False):
        warnings.append(
            "Журнал уже сформирован; повторный запуск без --resume/--force будет отклонён (код 2)."
        )
    return warnings


# --------------------------------------------------------------------------- #
# Inventory for tab 2 quick pickers
# --------------------------------------------------------------------------- #
def _dir_summary(path: Path, suffixes: tuple[str, ...]) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    total_size = 0
    if path.exists() and path.is_dir():
        try:
            for item in sorted(path.iterdir()):
                if item.is_file() and item.suffix.lower() in suffixes:
                    info = file_info(item)
                    if info["exists"]:
                        files.append({"name": item.name, "size": info["size"]})
                        total_size += info["size"]
        except OSError:
            pass
    return {
        "path": str(path),
        "display_path": display_path(path),
        "exists": path.exists() and path.is_dir(),
        "count": len(files),
        "total_size": total_size,
        "files": files[:12],
    }


def sources() -> dict[str, Any]:
    pdf_dirs = [
        _dir_summary(DEFAULT_SEARCHER_DOWNLOADS, (".pdf",)),
        _dir_summary(DEFAULT_PDF2MD_DOCS, (".pdf",)),
    ]
    md_dirs = [
        _dir_summary(DEFAULT_DM_DATA / "input", (".md", ".txt")),
        _dir_summary(DEFAULT_DM_DATA / "input_math", (".md", ".txt")),
    ]
    md_files: list[dict[str, Any]] = []
    for candidate in (
        DEFAULT_PDF2MD_OUTPUT,
        DEFAULT_PDF2MD_OUTPUT.with_suffix(".txt"),
        DEFAULT_DM_DATA / "input" / "converted.md",
    ):
        info = file_info(candidate)
        if info["exists"] and not info["is_dir"]:
            md_files.append(
                {
                    "path": str(candidate),
                    "display_path": display_path(candidate),
                    "size": info["size"],
                    "mtime": info["mtime"],
                }
            )
    data_dirs: list[dict[str, Any]] = []
    for candidate in (
        DEFAULT_DM_DATA,
        DEFAULT_DM_DATA / "input",
        DEFAULT_DM_DATA / "input_math",
        DEFAULT_DM_DATA.parent / "data_extra",
    ):
        if candidate.exists():
            data_dirs.append(
                {
                    "path": str(candidate),
                    "display_path": display_path(candidate),
                    "is_dir": candidate.is_dir(),
                }
            )
    return {
        "pdf_dirs": pdf_dirs,
        "md_dirs": md_dirs,
        "md_files": md_files,
        "defaults": {
            "cleanup_output": str(DEFAULT_PDF2MD_OUTPUT),
            "cleanup_output_display": display_path(DEFAULT_PDF2MD_OUTPUT),
            "searcher_downloads": str(DEFAULT_SEARCHER_DOWNLOADS),
            "searcher_downloads_display": display_path(DEFAULT_SEARCHER_DOWNLOADS),
            "pdf2md_docs": str(DEFAULT_PDF2MD_DOCS),
            "pdf2md_docs_display": display_path(DEFAULT_PDF2MD_DOCS),
            "dm_input": str(DEFAULT_DM_INPUT),
            "dm_input_display": display_path(DEFAULT_DM_INPUT),
            "dm_data": str(DEFAULT_DM_DATA),
            "dm_data_display": display_path(DEFAULT_DM_DATA),
        },
    }
