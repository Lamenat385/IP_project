"""Repository layout, interpreter resolution and path helpers.

All module boundaries are resolved once from this file's location so the
dashboard can be started from any working directory.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WEB_DIR: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = WEB_DIR.parent

MODULE_SEARCHER: Path = REPO_ROOT / "module_searcher"
MODULE_PDF2MD: Path = REPO_ROOT / "module_pdf2md"
MODULE_DB_MAKER: Path = REPO_ROOT / "module_database_maker"
MODULE_TOOLS: Path = REPO_ROOT / "module_tools"

WEB_DATA_DIR: Path = WEB_DIR / "data"
STATIC_DIR: Path = WEB_DIR / "static"

DEFAULT_SEARCHER_DIR: Path = MODULE_SEARCHER
DEFAULT_SEARCHER_THEMES: Path = MODULE_SEARCHER / "themes.txt"
DEFAULT_SEARCHER_DOWNLOADS: Path = MODULE_SEARCHER / "downloads"
DEFAULT_SEARCHER_LOGS: Path = MODULE_SEARCHER / "logs"

DEFAULT_PDF2MD_DIR: Path = MODULE_PDF2MD
DEFAULT_PDF2MD_DOCS: Path = MODULE_PDF2MD / "docs"
DEFAULT_PDF2MD_CACHE: Path = MODULE_PDF2MD / ".docling-cache"
DEFAULT_PDF2MD_OUTPUT: Path = MODULE_PDF2MD / "converted.md"

DEFAULT_DM_DIR: Path = MODULE_DB_MAKER
DEFAULT_DM_DATA: Path = MODULE_DB_MAKER / "data"
DEFAULT_DM_INPUT: Path = DEFAULT_DM_DATA / "input"
DEFAULT_DM_JOURNAL: Path = DEFAULT_DM_DATA / "journal.jsonl"
DEFAULT_KNOWLEDGE_DB: Path = DEFAULT_DM_DATA / "knowledge.db"

DEFAULT_LLM_URL: str = "http://127.0.0.1:8080"


def module_python(module_dir: Path) -> str:
    """Return the interpreter for *module_dir*: module venv if present."""

    candidates = (
        module_dir / ".venv" / "Scripts" / "python.exe",
        module_dir / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def resolve_path(value: Any, *, base_dir: Path = REPO_ROOT) -> Path:
    """Expand ``~`` and resolve *value* (relative paths use *base_dir*)."""

    if isinstance(value, Path):
        path = value
    else:
        text = str(value or "").strip()
        if not text:
            raise ValueError("путь не задан")
        path = Path(os.path.expanduser(text))
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve()


def resolve_optional_path(value: Any, *, base_dir: Path = REPO_ROOT) -> Path | None:
    """Like :func:`resolve_path` but returns ``None`` for an empty value."""

    if value is None:
        return None
    if isinstance(value, Path):
        return value.resolve()
    text = str(value).strip()
    if not text:
        return None
    return resolve_path(text, base_dir=base_dir)


def display_path(path: Path | str, *, base: Path = REPO_ROOT) -> str:
    """Short display form: repo-relative POSIX path when possible."""

    resolved = Path(path)
    try:
        return resolved.resolve().relative_to(base.resolve()).as_posix()
    except (ValueError, OSError):
        return str(resolved)


def iso_mtime(path: Path) -> str | None:
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def file_info(path: Path) -> dict[str, Any]:
    """Existence, size and mtime of a file or directory."""

    try:
        stat = path.stat()
    except OSError:
        return {"exists": False, "is_dir": False, "size": 0, "mtime": None}
    return {
        "exists": True,
        "is_dir": path.is_dir(),
        "size": int(stat.st_size),
        "mtime": iso_mtime(path),
    }


def list_files(directory: Path, suffix: str) -> list[Path]:
    """Sorted files with *suffix* directly inside *directory* (if it exists)."""

    if not directory.exists() or not directory.is_dir():
        return []
    try:
        return sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == suffix.lower()),
            key=lambda p: p.name,
        )
    except OSError:
        return []
