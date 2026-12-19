"""Unified file workspace for the dashboard.

All dashboard artifacts live in one directory tree (``IP_WORKSPACE_DIR`` or
``<repo>/workspace`` by default), so the user never has to pick source files or
paths::

    workspace/
      pdfs/                         downloaded PDFs (module_searcher)
      cleaned/cleaned.md            cleaned text (module_pdf2md)
      journals/<journal_id>/        one folder per journal (journal.jsonl,
                                    blocks.json, state.json, logs/)
      databases/                    knowledge-tree SQLite databases
      cache/docling/                docling JSON cache
      logs/searcher/                module_searcher run logs/events
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import REPO_ROOT, display_path, file_info, iso_mtime

DEFAULT_ROOT: Path = REPO_ROOT / "workspace"

_JOURNAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_TOKEN_RE = re.compile(r"[_\W]+", re.UNICODE)


def get_root() -> Path:
    """Root of the active workspace (tests can point ``IP_WORKSPACE_DIR``)."""

    override = os.environ.get("IP_WORKSPACE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_ROOT.resolve()


def _under(root: Path | str | None, *parts: str) -> Path:
    base = Path(root).resolve() if root is not None else get_root()
    return base.joinpath(*parts)


def pdfs_dir(root: Path | str | None = None) -> Path:
    return _under(root, "pdfs")


def cleaned_dir(root: Path | str | None = None) -> Path:
    return _under(root, "cleaned")


def cleaned_file(root: Path | str | None = None) -> Path:
    return cleaned_dir(root) / "cleaned.md"


def journals_dir(root: Path | str | None = None) -> Path:
    return _under(root, "journals")


def databases_dir(root: Path | str | None = None) -> Path:
    return _under(root, "databases")


def logs_dir(root: Path | str | None = None) -> Path:
    return _under(root, "logs")


def searcher_logs_dir(root: Path | str | None = None) -> Path:
    return logs_dir(root) / "searcher"


def docling_cache_dir(root: Path | str | None = None) -> Path:
    return _under(root, "cache", "docling")


def default_database_path(root: Path | str | None = None) -> Path:
    return databases_dir(root) / "knowledge.db"


def default_combined_path(root: Path | str | None = None) -> Path:
    return databases_dir(root) / "combined.db"


def ensure(root: Path | str | None = None) -> dict[str, Path]:
    """Create the workspace directory tree and return its key paths."""

    paths = {
        "root": _under(root),
        "pdfs": pdfs_dir(root),
        "cleaned": cleaned_dir(root),
        "journals": journals_dir(root),
        "databases": databases_dir(root),
        "logs": logs_dir(root),
        "searcher_logs": searcher_logs_dir(root),
        "docling_cache": docling_cache_dir(root),
    }
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def list_pdfs(root: Path | str | None = None) -> list[dict[str, Any]]:
    directory = pdfs_dir(root)
    if not directory.exists():
        return []
    result: list[dict[str, Any]] = []
    try:
        for path in sorted(directory.glob("*.pdf")):
            if not path.is_file():
                continue
            info = file_info(path)
            result.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "size": info["size"],
                    "mtime": info["mtime"],
                }
            )
    except OSError:
        return []
    return result


def cleaned_info(root: Path | str | None = None) -> dict[str, Any]:
    path = cleaned_file(root)
    info = file_info(path)
    chars = 0
    if info["exists"] and not info["is_dir"]:
        try:
            chars = len(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            chars = 0
    return {
        "path": str(path),
        "display_path": display_path(path),
        "exists": bool(info["exists"]),
        "size": info["size"],
        "mtime": info["mtime"],
        "chars": chars,
    }


# --------------------------------------------------------------------------- #
# Journals
# --------------------------------------------------------------------------- #
def validate_journal_id(journal_id: Any) -> str:
    value = str(journal_id or "").strip()
    if not _JOURNAL_ID_RE.match(value):
        raise ValueError(f"некорректный идентификатор журнала: {journal_id!r}")
    return value


def journal_dir(journal_id: Any, root: Path | str | None = None) -> Path:
    return journals_dir(root) / validate_journal_id(journal_id)


def journal_file_path(journal_id: Any, root: Path | str | None = None) -> Path:
    return journal_dir(journal_id, root) / "journal.jsonl"


def new_journal_id(root: Path | str | None = None) -> str:
    """Allocate a fresh unique journal id; never reuses an existing folder."""

    ensure(root)
    base = f"journal_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    directory = journals_dir(root)
    candidate = base
    suffix = 2
    while (directory / candidate).exists():
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _dedup_key(text: str, label: str) -> str:
    normalized = _TOKEN_RE.sub(" ", (text or "").casefold().replace("ё", "е"))
    return " ".join(normalized.split()) + "\x1f" + label


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def scan_journal_dir(
    directory: Path | str,
    *,
    journal_name: str | None = None,
    state_name: str | None = None,
    blocks_name: str | None = None,
) -> dict[str, Any]:
    """Read one journal folder and return the overview used by the UI/tests."""

    data_dir = Path(directory)
    journal_path = Path(journal_name) if journal_name else data_dir / "journal.jsonl"
    state_path = Path(state_name) if state_name else data_dir / "state.json"
    blocks_path = Path(blocks_name) if blocks_name else data_dir / "blocks.json"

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

    state_payload = _read_json_dict(state_path)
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

    blocks_summary: dict[str, Any] | None = None
    raw_blocks = _read_json_dict(blocks_path)
    if raw_blocks is not None:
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

    journal_info = file_info(journal_path)
    journal_id = data_dir.name
    return {
        "journal_id": journal_id,
        "paths": {
            "data_dir": str(data_dir),
            "data_dir_display": display_path(data_dir),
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
    }


def _journal_summary(directory: Path) -> dict[str, Any]:
    scan = scan_journal_dir(directory)
    journal = scan["journal"]
    journal_path = Path(scan["paths"]["journal"])
    state = scan["state"]
    blocks = scan["blocks"]
    created_at = journal.get("created_max") or journal.get("created_min") or iso_mtime(journal_path) or iso_mtime(directory)
    return {
        "id": directory.name,
        "name": directory.name,
        "dir": str(directory),
        "display_dir": display_path(directory),
        "journal_path": scan["paths"]["journal"],
        "display_journal": scan["paths"]["journal_display"],
        "created_at": created_at,
        "mtime": iso_mtime(journal_path) or iso_mtime(directory),
        "records": journal["records"],
        "unique": journal["unique"],
        "duplicates": journal["duplicates"],
        "labels": journal["labels"],
        "docs": journal["docs"],
        "size": journal["size"],
        "journal_exists": journal["exists"],
        "state": state,
        "blocks": blocks,
        "has_content": bool(
            journal["exists"] or state is not None or blocks is not None
        ),
    }


def list_journals(root: Path | str | None = None) -> list[dict[str, Any]]:
    directory = journals_dir(root)
    if not directory.exists() or not directory.is_dir():
        return []
    result: list[dict[str, Any]] = []
    try:
        children = [child for child in directory.iterdir() if child.is_dir()]
    except OSError:
        return []
    for child in children:
        if not _JOURNAL_ID_RE.match(child.name):
            continue
        if not any(
            (child / name).exists()
            for name in ("journal.jsonl", "state.json", "blocks.json")
        ):
            continue
        result.append(_journal_summary(child))
    result.sort(
        key=lambda item: (item.get("created_at") or "", item.get("id") or ""),
        reverse=True,
    )
    return result


def latest_journal(root: Path | str | None = None) -> dict[str, Any] | None:
    journals = list_journals(root)
    return journals[0] if journals else None


def journal_overview_by_id(
    journal_id: Any, root: Path | str | None = None
) -> dict[str, Any]:
    directory = journal_dir(journal_id, root)
    if not directory.exists() or not any(
        (directory / name).exists()
        for name in ("journal.jsonl", "state.json", "blocks.json")
    ):
        raise FileNotFoundError(f"журнал не найден: {journal_id}")
    return scan_journal_dir(directory)


def empty_journal_overview(root: Path | str | None = None) -> dict[str, Any]:
    directory = journals_dir(root)
    return {
        "journal_id": None,
        "paths": {
            "data_dir": str(directory),
            "data_dir_display": display_path(directory),
            "journal": str(directory / "journal.jsonl"),
            "journal_display": display_path(directory / "journal.jsonl"),
            "state": str(directory / "state.json"),
            "blocks": str(directory / "blocks.json"),
        },
        "journal": {
            "exists": False,
            "size": 0,
            "mtime": None,
            "records": 0,
            "unique": 0,
            "duplicates": 0,
            "malformed": 0,
            "labels": {"факт": 0, "закон": 0, "умение": 0},
            "docs": 0,
            "blocks_used": 0,
            "total_chars": 0,
            "created_min": "",
            "created_max": "",
            "by_doc": [],
            "recent": [],
        },
        "state": None,
        "blocks": None,
    }


def workspace_overview(root: Path | str | None = None) -> dict[str, Any]:
    """Summary of the unified workspace for the dashboard."""

    ensure(root)
    pdfs = list_pdfs(root)
    pdfs.sort(key=lambda item: (item.get("mtime") or "", item["name"]), reverse=True)
    pdfs_total = sum(item["size"] for item in pdfs)
    journals = list_journals(root)
    latest = journals[0] if journals else None
    return {
        "root": str(_under(root)),
        "display_root": display_path(_under(root)),
        "paths": {
            "pdfs": str(pdfs_dir(root)),
            "pdfs_display": display_path(pdfs_dir(root)),
            "cleaned": str(cleaned_file(root)),
            "cleaned_display": display_path(cleaned_file(root)),
            "journals": str(journals_dir(root)),
            "journals_display": display_path(journals_dir(root)),
            "databases": str(databases_dir(root)),
            "databases_display": display_path(databases_dir(root)),
            "logs": str(logs_dir(root)),
        },
        "pdfs": {
            "path": str(pdfs_dir(root)),
            "display_path": display_path(pdfs_dir(root)),
            "count": len(pdfs),
            "total_size": pdfs_total,
            "recent": pdfs[:20],
        },
        "cleaned": cleaned_info(root),
        "journals": journals,
        "latest_journal": latest,
    }
