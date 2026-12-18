"""module_searcher settings, themes management, inventory and model probe."""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import (
    DEFAULT_LLM_URL,
    DEFAULT_SEARCHER_DOWNLOADS,
    DEFAULT_SEARCHER_LOGS,
    DEFAULT_SEARCHER_THEMES,
    MODULE_SEARCHER,
    display_path,
    file_info,
    iso_mtime,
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

DEFAULTS: dict[str, Any] = {
    "themes_file": str(DEFAULT_SEARCHER_THEMES),
    "download_dir": str(DEFAULT_SEARCHER_DOWNLOADS),
    "log_dir": str(DEFAULT_SEARCHER_LOGS),
    "model": "",
    "llm_url": DEFAULT_LLM_URL,
    "region": "ru-ru",
    "safesearch": "moderate",
    "batch_min": 15,
    "batch_max": 35,
    "batch_delay_min": 3.0,
    "batch_delay_max": 5.0,
    "max_batches_per_theme": 20,
    "max_results_per_theme": 90,
    "max_search_pages": 8,
    "search_timeout": 10.0,
    "request_timeout": 40.0,
    "download_retries": 3,
    "max_file_mb": 120.0,
    "download_delay_min": 0.0,
    "download_delay_max": 0.0,
    "relevance_retries": 2,
    "relevance_timeout": 120.0,
    "model_error_relevant": False,
    "scan_sample_pages": 5,
    "scan_min_text_per_page": 80,
    "scan_min_image_coverage": 0.55,
    "keep_scans": False,
    "dry_run": False,
    "log_level": "INFO",
    "seed": None,
}

_REGIONS = ["ru-ru", "us-en", "uk-ua", "de-de", "fr-fr", "es-es", "wt-wt"]
_SAFESEARCH = ["on", "moderate", "off"]
_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]


def schema() -> dict[str, Any]:
    defaults = dict(DEFAULTS)
    return {
        "scope": "searcher",
        "title": "Поиск PDF (module_searcher)",
        "description": (
            "Поиск PDF через DuckDuckGo, фильтрация релевантности локальной LLM "
            "(llama.cpp), скачивание и отсев сканов."
        ),
        "defaults": defaults,
        "groups": [
            {
                "id": "paths",
                "title": "Файлы и каталоги",
                "advanced": True,
                "fields": [
                    {
                        "key": "themes_file",
                        "label": "Файл тем",
                        "type": "path",
                        "help": "Список тем (по одной в строке, # — комментарий). Управляется в блоке «Темы поиска».",
                    },
                    {
                        "key": "download_dir",
                        "label": "Папка загрузок",
                        "type": "path",
                        "help": "Куда сохраняются скачанные PDF.",
                    },
                    {
                        "key": "log_dir",
                        "label": "Папка логов",
                        "type": "path",
                        "help": "run_*.log и events_*.jsonl каждого запуска.",
                    },
                ],
            },
            {
                "id": "model",
                "title": "Модель и релевантность",
                "fields": [
                    {
                        "key": "llm_url",
                        "label": "URL llama.cpp",
                        "type": "text",
                        "placeholder": DEFAULT_LLM_URL,
                    },
                    {
                        "key": "model",
                        "label": "ID модели",
                        "type": "text",
                        "placeholder": "пусто — первая из /v1/models",
                        "help": "Если пусто, используется первая модель из GET /v1/models.",
                    },
                    {
                        "key": "relevance_timeout",
                        "label": "Таймаут оценки",
                        "advanced": True,
                        "type": "float",
                        "min": 1,
                        "step": 1,
                        "unit": "с",
                    },
                    {
                        "key": "relevance_retries",
                        "label": "Повторы оценки",
                        "advanced": True,
                        "type": "int",
                        "min": 0,
                        "help": "Сколько раз повторить запрос к модели при ошибке.",
                    },
                    {
                        "key": "model_error_relevant",
                        "label": "Считать документ релевантным при ошибке модели",
                        "advanced": True,
                        "type": "bool",
                        "help": "По умолчанию при ошибке модели документ отклоняется.",
                    },
                ],
            },
            {
                "id": "search",
                "title": "Поиск DuckDuckGo",
                "fields": [
                    {
                        "key": "region",
                        "label": "Регион",
                        "advanced": True,
                        "type": "select",
                        "options": [{"value": value, "label": value} for value in _REGIONS],
                    },
                    {
                        "key": "safesearch",
                        "label": "Безопасный поиск",
                        "advanced": True,
                        "type": "select",
                        "options": [
                            {"value": "on", "label": "on — строгий"},
                            {"value": "moderate", "label": "moderate — умеренный"},
                            {"value": "off", "label": "off — выключен"},
                        ],
                    },
                    {"key": "batch_min", "label": "Мин. размер пачки", "type": "int", "min": 1, "advanced": True},
                    {"key": "batch_max", "label": "Макс. размер пачки", "type": "int", "min": 1, "advanced": True},
                    {
                        "key": "batch_delay_min",
                        "label": "Пауза перед пачкой (мин)",
                        "advanced": True,
                        "type": "float",
                        "min": 0,
                        "step": 0.5,
                        "unit": "с",
                    },
                    {
                        "key": "batch_delay_max",
                        "label": "Пауза перед пачкой (макс)",
                        "advanced": True,
                        "type": "float",
                        "min": 0,
                        "step": 0.5,
                        "unit": "с",
                    },
                    {
                        "key": "max_batches_per_theme",
                        "label": "Макс. пачек на тему",
                        "type": "int",
                        "min": 1,
                    },
                    {
                        "key": "max_results_per_theme",
                        "label": "Макс. результатов на тему",
                        "type": "int",
                        "min": 1,
                    },
                    {
                        "key": "max_search_pages",
                        "label": "Макс. страниц выдачи",
                        "advanced": True,
                        "type": "int",
                        "min": 1,
                    },
                    {
                        "key": "search_timeout",
                        "label": "Таймаут поиска",
                        "advanced": True,
                        "type": "float",
                        "min": 1,
                        "step": 1,
                        "unit": "с",
                    },
                ],
            },
            {
                "id": "download",
                "title": "Скачивание PDF",
                "advanced": True,
                "fields": [
                    {
                        "key": "request_timeout",
                        "label": "Таймаут запроса",
                        "type": "float",
                        "min": 1,
                        "step": 1,
                        "unit": "с",
                    },
                    {"key": "download_retries", "label": "Повторы скачивания", "type": "int", "min": 0},
                    {
                        "key": "max_file_mb",
                        "label": "Макс. размер файла",
                        "type": "float",
                        "min": 0.1,
                        "step": 1,
                        "unit": "МБ",
                    },
                    {
                        "key": "download_delay_min",
                        "label": "Пауза после скачивания (мин)",
                        "type": "float",
                        "min": 0,
                        "step": 0.1,
                        "unit": "с",
                    },
                    {
                        "key": "download_delay_max",
                        "label": "Пауза после скачивания (макс)",
                        "type": "float",
                        "min": 0,
                        "step": 0.1,
                        "unit": "с",
                    },
                ],
            },
            {
                "id": "scan",
                "title": "Проверка сканов",
                "advanced": True,
                "fields": [
                    {"key": "scan_sample_pages", "label": "Проверять страниц", "type": "int", "min": 1},
                    {
                        "key": "scan_min_text_per_page",
                        "label": "Мин. символов на странице",
                        "type": "int",
                        "min": 0,
                    },
                    {
                        "key": "scan_min_image_coverage",
                        "label": "Мин. покрытие изображениями",
                        "type": "float",
                        "min": 0,
                        "max": 1,
                        "step": 0.05,
                    },
                    {
                        "key": "keep_scans",
                        "label": "Оставлять сканы (не удалять)",
                        "type": "bool",
                    },
                ],
            },
            {
                "id": "run",
                "title": "Запуск и диагностика",
                "fields": [
                    {
                        "key": "dry_run",
                        "label": "Dry-run (только поиск и оценка, без скачивания)",
                        "type": "bool",
                    },
                    {
                        "key": "log_level",
                        "label": "Уровень логирования",
                        "advanced": True,
                        "type": "select",
                        "options": [{"value": value, "label": value} for value in _LOG_LEVELS],
                    },
                    {
                        "key": "seed",
                        "label": "Seed",
                        "advanced": True,
                        "type": "int",
                        "nullable": True,
                        "placeholder": "случайный",
                        "help": "Пусто — без фиксированного seed.",
                    },
                ],
            },
        ],
        "presets": [
            {
                "id": "standard",
                "label": "Стандарт",
                "description": "Значения по умолчанию module_searcher.",
                "values": {},
            },
            {
                "id": "quick",
                "label": "Быстрый обзор",
                "description": "Dry-run, 1 пачка на тему, до 10 результатов на тему.",
                "values": {
                    "dry_run": True,
                    "max_batches_per_theme": 1,
                    "max_results_per_theme": 10,
                    "batch_min": 5,
                    "batch_max": 10,
                    "max_search_pages": 2,
                    "search_timeout": 8.0,
                },
            },
            {
                "id": "deep",
                "label": "Глубокий поиск",
                "description": "Больше пачек, страниц и результатов на тему.",
                "values": {
                    "max_batches_per_theme": 30,
                    "max_results_per_theme": 150,
                    "max_search_pages": 12,
                    "download_retries": 4,
                    "relevance_retries": 3,
                },
            },
            {
                "id": "dry",
                "label": "Только проверить выдачу",
                "description": "Ничего не скачивает (dry-run), полные лимиты поиска.",
                "values": {"dry_run": True},
            },
        ],
    }


def default_settings() -> dict[str, Any]:
    return dict(DEFAULTS)


def normalize_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise SettingsError("настройки должны быть объектом")
    merged = dict(DEFAULTS)
    merged.update(raw)

    settings: dict[str, Any] = {
        "themes_file": str(resolve_path(merged["themes_file"], base_dir=MODULE_SEARCHER)),
        "download_dir": str(resolve_path(merged["download_dir"], base_dir=MODULE_SEARCHER)),
        "log_dir": str(resolve_path(merged["log_dir"], base_dir=MODULE_SEARCHER)),
        "model": to_text(merged.get("model"), "ID модели"),
        "llm_url": to_text(merged.get("llm_url"), "URL llama.cpp", allow_empty=False).rstrip("/"),
        "region": to_text(merged.get("region"), "Регион", allow_empty=False),
        "safesearch": to_choice(merged.get("safesearch"), "Безопасный поиск", _SAFESEARCH),
        "batch_min": to_int(merged.get("batch_min"), "Мин. размер пачки", minimum=1),
        "batch_max": to_int(merged.get("batch_max"), "Макс. размер пачки", minimum=1),
        "batch_delay_min": to_float(merged.get("batch_delay_min"), "Пауза перед пачкой (мин)", minimum=0),
        "batch_delay_max": to_float(merged.get("batch_delay_max"), "Пауза перед пачкой (макс)", minimum=0),
        "max_batches_per_theme": to_int(
            merged.get("max_batches_per_theme"), "Макс. пачек на тему", minimum=1
        ),
        "max_results_per_theme": to_int(
            merged.get("max_results_per_theme"), "Макс. результатов на тему", minimum=1
        ),
        "max_search_pages": to_int(merged.get("max_search_pages"), "Макс. страниц выдачи", minimum=1),
        "search_timeout": to_float(merged.get("search_timeout"), "Таймаут поиска", minimum=1),
        "request_timeout": to_float(merged.get("request_timeout"), "Таймаут запроса", minimum=1),
        "download_retries": to_int(merged.get("download_retries"), "Повторы скачивания", minimum=0),
        "max_file_mb": to_float(merged.get("max_file_mb"), "Макс. размер файла", minimum=0.1),
        "download_delay_min": to_float(
            merged.get("download_delay_min"), "Пауза после скачивания (мин)", minimum=0
        ),
        "download_delay_max": to_float(
            merged.get("download_delay_max"), "Пауза после скачивания (макс)", minimum=0
        ),
        "relevance_retries": to_int(merged.get("relevance_retries"), "Повторы оценки", minimum=0),
        "relevance_timeout": to_float(merged.get("relevance_timeout"), "Таймаут оценки", minimum=1),
        "model_error_relevant": to_bool(merged.get("model_error_relevant"), "Релевантность при ошибке модели"),
        "scan_sample_pages": to_int(merged.get("scan_sample_pages"), "Проверять страниц", minimum=1),
        "scan_min_text_per_page": to_int(
            merged.get("scan_min_text_per_page"), "Мин. символов на странице", minimum=0
        ),
        "scan_min_image_coverage": to_float(
            merged.get("scan_min_image_coverage"), "Мин. покрытие изображениями", minimum=0, maximum=1
        ),
        "keep_scans": to_bool(merged.get("keep_scans"), "Оставлять сканы"),
        "dry_run": to_bool(merged.get("dry_run"), "Dry-run"),
        "log_level": to_choice(merged.get("log_level"), "Уровень логирования", _LOG_LEVELS),
        "seed": to_int(merged.get("seed"), "Seed", nullable=True),
    }
    if settings["batch_max"] < settings["batch_min"]:
        raise SettingsError("«Макс. размер пачки» должен быть >= «Мин. размер пачки»")
    if settings["batch_delay_max"] < settings["batch_delay_min"]:
        raise SettingsError("«Пауза перед пачкой (макс)» должна быть >= минимума")
    if settings["download_delay_max"] < settings["download_delay_min"]:
        raise SettingsError("«Пауза после скачивания (макс)» должна быть >= минимума")
    return settings


def build_command(settings: dict[str, Any], *, python: str | None = None) -> dict[str, Any]:
    """Return a job step dict for module_searcher/run.py."""

    values = normalize_settings(settings)
    interpreter = python or module_python(MODULE_SEARCHER)
    argv: list[str] = [interpreter, "run.py"]
    argv += ["--themes-file", values["themes_file"]]
    argv += ["--download-dir", values["download_dir"]]
    argv += ["--log-dir", values["log_dir"]]
    argv += ["--llm-url", values["llm_url"]]
    if values["model"]:
        argv += ["--model", values["model"]]
    argv += ["--region", values["region"]]
    argv += ["--safesearch", values["safesearch"]]
    argv += ["--batch-min", str(values["batch_min"])]
    argv += ["--batch-max", str(values["batch_max"])]
    argv += ["--batch-delay-min", f"{values['batch_delay_min']:g}"]
    argv += ["--batch-delay-max", f"{values['batch_delay_max']:g}"]
    argv += ["--max-batches-per-theme", str(values["max_batches_per_theme"])]
    argv += ["--max-results-per-theme", str(values["max_results_per_theme"])]
    argv += ["--max-search-pages", str(values["max_search_pages"])]
    argv += ["--search-timeout", f"{values['search_timeout']:g}"]
    argv += ["--request-timeout", f"{values['request_timeout']:g}"]
    argv += ["--download-retries", str(values["download_retries"])]
    argv += ["--max-file-mb", f"{values['max_file_mb']:g}"]
    argv += ["--download-delay-min", f"{values['download_delay_min']:g}"]
    argv += ["--download-delay-max", f"{values['download_delay_max']:g}"]
    argv += ["--relevance-retries", str(values["relevance_retries"])]
    argv += ["--relevance-timeout", f"{values['relevance_timeout']:g}"]
    argv.append("--model-error-relevant" if values["model_error_relevant"] else "--no-model-error-relevant")
    argv += ["--scan-sample-pages", str(values["scan_sample_pages"])]
    argv += ["--scan-min-text-per-page", str(values["scan_min_text_per_page"])]
    argv += ["--scan-min-image-coverage", f"{values['scan_min_image_coverage']:g}"]
    argv.append("--keep-scans" if values["keep_scans"] else "--no-keep-scans")
    argv.append("--dry-run" if values["dry_run"] else "--no-dry-run")
    argv += ["--log-level", values["log_level"]]
    if values["seed"] is not None:
        argv += ["--seed", str(values["seed"])]
    return {
        "name": "module_searcher: поиск PDF",
        "argv": argv,
        "cwd": str(MODULE_SEARCHER),
        "env": {},
        "settings": values,
    }


# --------------------------------------------------------------------------- #
# Themes
# --------------------------------------------------------------------------- #
def read_themes(path: Path | None = None) -> list[str]:
    target = path or DEFAULT_SEARCHER_THEMES
    if not target.exists() or not target.is_file():
        return []
    themes: list[str] = []
    for raw_line in target.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line not in themes:
            themes.append(line)
    return themes


def write_themes(themes: Any, path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_SEARCHER_THEMES
    clean = to_list(themes, "Темы поиска")
    target.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(clean) + ("\n" if clean else "")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return {
        "path": str(target),
        "display_path": display_path(target),
        "themes": clean,
        "count": len(clean),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }


def themes_info(path_value: Any = None) -> dict[str, Any]:
    target = (
        resolve_path(path_value, base_dir=MODULE_SEARCHER)
        if path_value
        else DEFAULT_SEARCHER_THEMES
    )
    themes = read_themes(target)
    info = file_info(target)
    return {
        "path": str(target),
        "display_path": display_path(target),
        "exists": info["exists"],
        "size": info["size"],
        "mtime": info["mtime"],
        "themes": themes,
        "count": len(themes),
    }


# --------------------------------------------------------------------------- #
# Overview / inventory
# --------------------------------------------------------------------------- #
def _theme_slug_from_name(name: str) -> str:
    if "__" in name:
        return name.split("__", 1)[0] or "—"
    return "разное"


def _parse_events(path: Path) -> dict[str, Any]:
    """Summarize one events_*.jsonl file."""

    events: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    events.append(item)
    except OSError:
        return {}

    started = events[0].get("ts", "") if events else ""
    finished = ""
    status = "без завершения"
    summary: dict[str, Any] = {}
    abort_reason = ""
    counts: dict[str, int] = {}
    for item in events:
        event = str(item.get("event") or "")
        counts[event] = counts.get(event, 0) + 1
        if event == "run_end":
            status = "завершён"
            finished = str(item.get("finished") or item.get("ts") or "")
            summary = {
                key: item.get(key, 0)
                for key in (
                    "themes",
                    "search_pages",
                    "results_seen",
                    "pdf_candidates",
                    "relevant",
                    "downloaded",
                    "download_failed",
                    "download_skipped",
                    "scans_found",
                    "scans_deleted",
                    "kept",
                    "errors",
                )
            }
            summary["per_theme"] = item.get("per_theme") or {}
        elif event == "run_aborted":
            status = "прерван"
            abort_reason = str(item.get("reason") or item.get("error") or "")
            finished = str(item.get("ts") or "")
    if status == "без завершения" and counts.get("run_start"):
        pass
    return {
        "started": started,
        "finished": finished,
        "status": status,
        "abort_reason": abort_reason,
        "summary": summary,
        "event_counts": counts,
        "events": len(events),
    }


def overview(
    *,
    themes_file: str | None = None,
    download_dir: str | None = None,
    log_dir: str | None = None,
) -> dict[str, Any]:
    themes_target = (
        resolve_path(themes_file, base_dir=MODULE_SEARCHER)
        if themes_file
        else DEFAULT_SEARCHER_THEMES
    )
    downloads = (
        resolve_path(download_dir, base_dir=MODULE_SEARCHER)
        if download_dir
        else DEFAULT_SEARCHER_DOWNLOADS
    )
    logs = (
        resolve_path(log_dir, base_dir=MODULE_SEARCHER)
        if log_dir
        else DEFAULT_SEARCHER_LOGS
    )
    themes = read_themes(themes_target)

    pdfs: list[dict[str, Any]] = []
    if downloads.exists() and downloads.is_dir():
        try:
            for path in sorted(downloads.glob("*.pdf")):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                pdfs.append(
                    {
                        "name": path.name,
                        "path": str(path),
                        "size": int(stat.st_size),
                        "mtime": iso_mtime(path),
                        "theme": _theme_slug_from_name(path.name),
                    }
                )
        except OSError:
            pdfs = []
    pdfs.sort(key=lambda item: (item.get("mtime") or "", item["name"]), reverse=True)
    by_theme: dict[str, dict[str, Any]] = {}
    for pdf in pdfs:
        bucket = by_theme.setdefault(pdf["theme"], {"theme": pdf["theme"], "files": 0, "size": 0})
        bucket["files"] += 1
        bucket["size"] += pdf["size"]
    theme_stats = sorted(by_theme.values(), key=lambda item: (-item["files"], item["theme"]))

    runs: list[dict[str, Any]] = []
    if logs.exists() and logs.is_dir():
        try:
            event_files = sorted(
                logs.glob("events_*.jsonl"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0,
                reverse=True,
            )
        except OSError:
            event_files = []
        for event_path in event_files[:40]:
            run_id = event_path.stem[len("events_") :]
            parsed = _parse_events(event_path)
            log_file = logs / f"run_{run_id}.log"
            runs.append(
                {
                    "run_id": run_id,
                    "started": parsed.get("started", ""),
                    "finished": parsed.get("finished", ""),
                    "status": parsed.get("status", "без завершения"),
                    "abort_reason": parsed.get("abort_reason", ""),
                    "summary": parsed.get("summary", {}),
                    "event_counts": parsed.get("event_counts", {}),
                    "events": parsed.get("events", 0),
                    "events_file": str(event_path),
                    "log_file": str(log_file),
                    "log_exists": log_file.exists(),
                    "log_size": file_info(log_file)["size"],
                }
            )
            if len(runs) >= 15:
                break

    return {
        "themes": {
            "path": str(themes_target),
            "display_path": display_path(themes_target),
            "exists": themes_target.exists(),
            "count": len(themes),
            "themes": themes[:100],
        },
        "downloads": {
            "path": str(downloads),
            "display_path": display_path(downloads),
            "exists": downloads.exists(),
            "count": len(pdfs),
            "total_size": sum(item["size"] for item in pdfs),
            "by_theme": theme_stats,
            "recent": pdfs[:20],
        },
        "logs": {
            "path": str(logs),
            "display_path": display_path(logs),
            "exists": logs.exists(),
        },
        "runs": runs,
    }


def run_details(log_dir_value: Any, run_id: str, *, tail: int = 200) -> dict[str, Any]:
    if not run_id or any(ch in run_id for ch in "/\\.."):
        raise SettingsError("некорректный идентификатор запуска")
    logs = (
        resolve_path(log_dir_value, base_dir=MODULE_SEARCHER)
        if log_dir_value
        else DEFAULT_SEARCHER_LOGS
    )
    event_path = logs / f"events_{run_id}.jsonl"
    log_path = logs / f"run_{run_id}.log"
    if not event_path.exists() and not log_path.exists():
        raise FileNotFoundError(f"запуск не найден: {run_id}")
    parsed = _parse_events(event_path) if event_path.exists() else {}
    log_tail = ""
    if log_path.exists():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        log_tail = "\n".join(lines[-tail:])
    return {
        "run_id": run_id,
        "events": parsed,
        "events_file": str(event_path),
        "log_file": str(log_path),
        "log_tail": log_tail,
        "log_exists": log_path.exists(),
    }


# --------------------------------------------------------------------------- #
# Model probe
# --------------------------------------------------------------------------- #
def probe_llm(url: str = DEFAULT_LLM_URL, *, timeout: float = 2.0) -> dict[str, Any]:
    base = str(url or DEFAULT_LLM_URL).strip().rstrip("/")
    started = time.perf_counter()
    result: dict[str, Any] = {
        "url": base,
        "online": False,
        "models": [],
        "model": "",
        "error": "",
        "latency_ms": None,
    }
    request = urllib.request.Request(
        f"{base}/v1/models",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(1024 * 1024)
            status = getattr(response, "status", 200)
        if status >= 400:
            result["error"] = f"HTTP {status}"
            return result
        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            result["error"] = "сервер вернул не JSON"
            return result
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not entries and isinstance(payload, dict):
            entries = payload.get("models")
        if not isinstance(entries, list):
            entries = []
        models: list[str] = []
        for entry in entries:
            value = None
            if isinstance(entry, dict):
                for key in ("id", "model", "name"):
                    candidate = entry.get(key)
                    if isinstance(candidate, str) and candidate:
                        value = candidate
                        break
            elif isinstance(entry, str) and entry:
                value = entry
            if value and value not in models:
                models.append(value)
        result["online"] = True
        result["models"] = models
        result["model"] = models[0] if models else ""
    except urllib.error.HTTPError as exc:
        result["error"] = f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        result["error"] = str(getattr(exc, "reason", exc))
    finally:
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result
