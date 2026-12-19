"""Tab 2 backend: PDF cleanup (module_pdf2md) and journal creation (module_database_maker)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import workspace
from .paths import (
    DEFAULT_LLM_URL,
    MODULE_DB_MAKER,
    MODULE_PDF2MD,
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
    "ocr": "auto",
    "formulas": True,
    "ocr_engine": "auto",
    "ocr_lang": "",
    "tables": True,
    "device": "auto",
    "pages": "",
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

CLEANUP_INTERNAL_DEFAULTS: dict[str, Any] = {
    "format": "md",
    "recursive": False,
    "split": False,
    "title": "",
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
            "PDF из общей папки workspace/pdfs очищаются в workspace/cleaned/cleaned.md "
            "(docling: OCR, формулы, очистка). Выбор файлов и путей не требуется."
        ),
        "defaults": dict(CLEANUP_DEFAULTS),
        "groups": [
            {
                "id": "extraction",
                "title": "Распознавание",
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
                        "key": "formulas",
                        "label": "Распознавать формулы (LaTeX)",
                        "type": "bool",
                        "help": "Главный источник времени выполнения; отключение ускоряет конвертацию.",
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
                        "help": "Через запятую или пробел: ru, en (easyocr/tesseract) или cyrillic (rapidocr).",
                    },
                    {
                        "key": "tables",
                        "label": "Распознавать таблицы",
                        "advanced": True,
                        "type": "bool",
                    },
                    {
                        "key": "device",
                        "label": "Устройство",
                        "advanced": True,
                        "type": "select",
                        "help": "auto — CUDA при наличии; при нехватке видеопамяти выберите cpu.",
                        "options": [{"value": value, "label": value} for value in _DEVICES],
                    },
                    {
                        "key": "pages",
                        "label": "Диапазон страниц",
                        "advanced": True,
                        "type": "text",
                        "placeholder": "1-20 или 5",
                        "help": "Пусто — все страницы.",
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
                    {"key": "keep_headers_footers", "label": "Оставлять колонтитулы", "advanced": True, "type": "bool"},
                    {"key": "keep_repeated_lines", "label": "Оставлять повторяющиеся строки", "advanced": True, "type": "bool"},
                    {"key": "drop_toc", "label": "Удалять оглавление (TOC)", "advanced": True, "type": "bool"},
                    {"key": "dehyphenate", "label": "Склеивать переносы слов", "advanced": True, "type": "bool"},
                    {"key": "keep_page_numbers", "label": "Оставлять номера страниц", "advanced": True, "type": "bool"},
                    {"key": "keep_noise", "label": "Оставлять строки-шум", "advanced": True, "type": "bool"},
                    {"key": "keep_references", "label": "Оставлять список литературы", "advanced": True, "type": "bool"},
                    {"key": "collapse_whitespace", "label": "Схлопывать пробелы и пустые строки", "advanced": True, "type": "bool"},
                    {"key": "fix_symbols", "label": "Чинить символы (≠, ′, «» и HTML-сущности)", "advanced": True, "type": "bool"},
                    {"key": "sanitize_formulas", "label": "Чистить LaTeX-формулы", "advanced": True, "type": "bool"},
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
                "description": "Значения docconvert по умолчанию + кэш docling в workspace.",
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
    return {
        **CLEANUP_INTERNAL_DEFAULTS,
        **CLEANUP_DEFAULTS,
        "inputs": [str(workspace.pdfs_dir())],
        "output": str(workspace.cleaned_file()),
        "cache_dir": str(workspace.docling_cache_dir()),
    }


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
        output_raw = str(workspace.cleaned_file().with_suffix(f".{fmt}"))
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
}

JOURNAL_INTERNAL_DEFAULTS: dict[str, Any] = {
    "recursive": False,
    "blocks_file": "",
    "journal_file": "",
    "state_file": "",
    "log_dir": "",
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
        "title": "Новый журнал (module_database_maker)",
        "description": (
            "Каждый запуск создаёт новый журнал в workspace/journals/<journal_id>/ "
            "из workspace/cleaned/cleaned.md. Предыдущие журналы сохраняются."
        ),
        "defaults": dict(JOURNAL_DEFAULTS),
        "groups": [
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
        ],
        "presets": [
            {
                "id": "standard",
                "label": "Стандарт",
                "description": "Значения по умолчанию module_database_maker.",
                "values": {},
            },
            {
                "id": "draft",
                "label": "Черновик (5 блоков)",
                "description": "Обработать только первые 5 блоков нового журнала.",
                "values": {"limit": 5},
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
    return {
        **JOURNAL_INTERNAL_DEFAULTS,
        **JOURNAL_DEFAULTS,
        "inputs": [str(workspace.cleaned_file())],
        "data_dir": str(workspace.journals_dir()),
    }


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
# Journal overview / workspace helpers
# --------------------------------------------------------------------------- #
def journal_overview(
    *,
    data_dir: str | None = None,
    journal: str | None = None,
    state: str | None = None,
    blocks: str | None = None,
    journal_id: str | None = None,
) -> dict[str, Any]:
    """Return the overview of one journal (workspace id, explicit dir, or latest)."""

    if journal_id is not None:
        directory = workspace.journal_dir(journal_id)
    elif data_dir:
        directory = resolve_path(data_dir, base_dir=MODULE_DB_MAKER)
    else:
        latest = workspace.latest_journal()
        if latest is None:
            return workspace.empty_journal_overview()
        directory = Path(latest["dir"])
    return workspace.scan_journal_dir(
        directory,
        journal_name=journal,
        state_name=state,
        blocks_name=blocks,
    )
