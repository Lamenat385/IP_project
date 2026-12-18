"""Tab 3 backend: knowledge DB inventory, operations and command builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import analytics
from .paths import (
    DEFAULT_DM_DATA,
    DEFAULT_KNOWLEDGE_DB,
    DEFAULT_LLM_URL,
    MODULE_DB_MAKER,
    display_path,
    file_info,
    iso_mtime,
    module_python,
    resolve_path,
)
from .validation import (
    SettingsError,
    to_bool,
    to_float,
    to_int,
    to_list,
    to_text,
)

KB_DEFAULTS: dict[str, Any] = {
    "llm_url": DEFAULT_LLM_URL,
    "model": "",
    "timeout": 300.0,
    "max_tokens": 3072,
    "leaf_cap": 20,
    "max_depth": 4,
    "batch_size": 60,
    "overwrite": False,
}

_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]


def schema() -> dict[str, Any]:
    return {
        "scope": "kb",
        "title": "Операции над БД знаний (kb.py)",
        "description": (
            "Сборка дерева из журналов (build), добавление журнала в существующую БД "
            "(add) и слияние двух БД (merge). Модель — локальный llama.cpp."
        ),
        "defaults": dict(KB_DEFAULTS),
        "groups": [
            {
                "id": "llm",
                "title": "LLM и параметры дерева",
                "fields": [
                    {"key": "llm_url", "label": "URL llama.cpp", "type": "text", "placeholder": DEFAULT_LLM_URL},
                    {
                        "key": "model",
                        "label": "ID модели",
                        "type": "text",
                        "placeholder": "пусто — первая из /v1/models",
                    },
                    {"key": "timeout", "label": "Таймаут запроса", "type": "float", "min": 1, "step": 10, "unit": "с", "advanced": True},
                    {"key": "max_tokens", "label": "Лимит токенов ответа", "type": "int", "min": 64, "advanced": True},
                    {
                        "key": "leaf_cap",
                        "label": "Лимит записей в узле (leaf-cap)",
                        "advanced": True,
                        "type": "int",
                        "min": 1,
                        "help": "Узел с большим числом прямых записей дробится на подтемы.",
                    },
                    {"key": "max_depth", "label": "Макс. глубина дерева", "type": "int", "min": 0, "advanced": True},
                    {
                        "key": "batch_size",
                        "label": "Размер батча",
                        "advanced": True,
                        "type": "int",
                        "min": 1,
                        "help": "Сколько элементов уходит в один запрос классификации/назначения.",
                    },
                ],
            }
        ],
        "presets": [
            {
                "id": "standard",
                "label": "Стандарт",
                "description": "leaf-cap 20, глубина 4, батч 60.",
                "values": {},
            },
            {
                "id": "fine",
                "label": "Мельче (leaf-cap 30)",
                "description": "Меньше дроблений и неразобранных записей: leaf-cap 30, батч 30.",
                "values": {"leaf_cap": 30, "batch_size": 30},
            },
            {
                "id": "big",
                "label": "Крупные узлы",
                "description": "leaf-cap 50, глубина 3 — меньше узлов и вызовов.",
                "values": {"leaf_cap": 50, "max_depth": 3},
            },
        ],
    }


def default_settings() -> dict[str, Any]:
    return dict(KB_DEFAULTS)


def normalize_settings(
    raw: dict[str, Any] | None, *, check_paths: bool = False
) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise SettingsError("настройки БД должны быть объектом")
    merged = dict(KB_DEFAULTS)
    merged.update(raw)
    settings = {
        "llm_url": to_text(merged.get("llm_url"), "URL llama.cpp", allow_empty=False).rstrip("/"),
        "model": to_text(merged.get("model"), "ID модели"),
        "timeout": to_float(merged.get("timeout"), "Таймаут запроса", minimum=1),
        "max_tokens": to_int(merged.get("max_tokens"), "Лимит токенов", minimum=1),
        "leaf_cap": to_int(merged.get("leaf_cap"), "leaf-cap", minimum=1),
        "max_depth": to_int(merged.get("max_depth"), "Макс. глубина", minimum=0),
        "batch_size": to_int(merged.get("batch_size"), "Размер батча", minimum=1),
        "overwrite": to_bool(merged.get("overwrite"), "Перезапись"),
    }
    return settings


def _existing(path_text: str, label: str) -> str:
    if not str(path_text or "").strip():
        raise SettingsError(f"{label} не указан")
    path = resolve_path(path_text, base_dir=MODULE_DB_MAKER)
    if not path.exists():
        raise SettingsError(f"{label} не найден: {path}")
    return str(path)


def _target_db(path_text: Any) -> Path:
    target = resolve_path(path_text, base_dir=MODULE_DB_MAKER)
    if target.suffix.lower() != ".db":
        # kb.py accepts any filename, but a .db suffix keeps the inventory clean
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _common_flags(settings: dict[str, Any]) -> list[str]:
    argv = ["--llm-url", settings["llm_url"]]
    if settings["model"]:
        argv += ["--model", settings["model"]]
    argv += ["--timeout", f"{settings['timeout']:g}"]
    argv += ["--max-tokens", str(settings["max_tokens"])]
    argv += ["--leaf-cap", str(settings["leaf_cap"])]
    argv += ["--max-depth", str(settings["max_depth"])]
    argv += ["--batch-size", str(settings["batch_size"])]
    return argv


def build_command(
    operation: str, params: dict[str, Any] | None, *, python: str | None = None
) -> dict[str, Any]:
    """Build a job step dict for ``kb.py build|add|merge``."""

    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise SettingsError("параметры операции должны быть объектом")
    op = str(operation or "").strip().lower()
    settings = normalize_settings(params)
    interpreter = python or module_python(MODULE_DB_MAKER)
    common = _common_flags(settings)

    if op == "build":
        journals_raw = to_list(params.get("journals"), "Журналы")
        if not journals_raw:
            raise SettingsError("укажите хотя бы один журнал (.jsonl) для сборки БД")
        journals = [_existing(item, "журнал") for item in journals_raw]
        db = _target_db(params.get("db") or DEFAULT_KNOWLEDGE_DB)
        if db.exists() and not settings["overwrite"]:
            raise SettingsError(
                f"БД уже существует: {db} — включите перезапись (--overwrite) "
                "или укажите новый путь"
            )
        argv = [interpreter, "kb.py", "build", "--journal", *journals, "--db", str(db)]
        if settings["overwrite"]:
            argv.append("--overwrite")
        argv += common
        label = "kb.py build: новая БД"
        meta = {"operation": op, "db": str(db), "journals": journals}
    elif op == "add":
        db = _existing(str(params.get("db") or ""), "БД")
        journals_raw = to_list(params.get("journals"), "Журналы")
        if not journals_raw:
            raise SettingsError("укажите хотя бы один журнал (.jsonl) для добавления")
        journals = [_existing(item, "журнал") for item in journals_raw]
        argv = [interpreter, "kb.py", "add", "--db", db, "--journal", *journals]
        argv += common
        label = "kb.py add: добавление журнала"
        meta = {"operation": op, "db": db, "journals": journals}
    elif op == "merge":
        a = _existing(str(params.get("a") or ""), "БД A")
        b = _existing(str(params.get("b") or ""), "БД B")
        out_raw = to_text(params.get("out"), "Выходная БД", allow_empty=False)
        out = _target_db(out_raw)
        if out.resolve() in (Path(a).resolve(), Path(b).resolve()):
            raise SettingsError("выходная БД (--out) не должна совпадать с --a или --b")
        if out.exists() and not settings["overwrite"]:
            raise SettingsError(
                f"выходная БД уже существует: {out} — включите перезапись "
                "(--overwrite) или укажите новый путь"
            )
        argv = [interpreter, "kb.py", "merge", "--a", a, "--b", b, "--out", str(out)]
        if settings["overwrite"]:
            argv.append("--overwrite")
        argv += common
        label = "kb.py merge: слияние БД"
        meta = {"operation": op, "a": a, "b": b, "out": str(out)}
    else:
        raise SettingsError(f"неизвестная операция: {operation!r}")
    return {
        "name": label,
        "argv": argv,
        "cwd": str(MODULE_DB_MAKER),
        "env": {},
        "settings": settings,
        "meta": meta,
    }


# --------------------------------------------------------------------------- #
# Inventory
# --------------------------------------------------------------------------- #
def list_databases() -> list[dict[str, Any]]:
    data_dir = DEFAULT_DM_DATA
    candidates: list[Path] = []
    if data_dir.exists() and data_dir.is_dir():
        try:
            candidates = sorted(
                (path for path in data_dir.glob("*.db") if path.is_file()),
                key=lambda path: path.stat().st_mtime if path.exists() else 0,
                reverse=True,
            )
        except OSError:
            candidates = []
    result: list[dict[str, Any]] = []
    for path in candidates:
        info = file_info(path)
        item: dict[str, Any] = {
            "path": str(path),
            "name": path.name,
            "display_path": display_path(path),
            "size": info["size"],
            "mtime": info["mtime"],
            "valid": True,
            "error": "",
        }
        try:
            summary = analytics.quick_overview(path)
            item["summary"] = summary
        except Exception as exc:  # noqa: BLE001 - show broken files in the list
            item["valid"] = False
            item["error"] = str(exc)
            item["summary"] = None
        result.append(item)
    return result


def list_journals() -> list[dict[str, Any]]:
    data_dir = DEFAULT_DM_DATA
    result: list[dict[str, Any]] = []
    if data_dir.exists() and data_dir.is_dir():
        try:
            paths = sorted(
                data_dir.rglob("*.jsonl"),
                key=lambda path: path.stat().st_mtime if path.exists() else 0,
                reverse=True,
            )
        except OSError:
            paths = []
        for path in paths:
            if path.parent.name == "logs":
                continue
            if not path.is_file():
                continue
            info = file_info(path)
            result.append(
                {
                    "path": str(path),
                    "name": path.name,
                    "display_path": display_path(path),
                    "size": info["size"],
                    "mtime": info["mtime"],
                }
            )
    return result
