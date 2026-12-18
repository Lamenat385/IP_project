"""Persisted named setting presets for the dashboard.

Stored as a small JSON file under ``module_web/data/presets.json``::

    {"searcher": {"Мой пресет": {"batch_min": 5, ...}}, ...}
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

_ALLOWED_SCOPES = {"searcher", "cleanup", "journal", "kb"}


class PresetStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        for scope, presets in raw.items():
            if scope not in _ALLOWED_SCOPES or not isinstance(presets, dict):
                continue
            clean: dict[str, dict[str, Any]] = {}
            for name, values in presets.items():
                if isinstance(name, str) and name.strip() and isinstance(values, dict):
                    clean[name.strip()] = values
            self._data[scope] = clean

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @staticmethod
    def _require_scope(scope: str) -> str:
        if scope not in _ALLOWED_SCOPES:
            raise ValueError(f"неизвестная область пресетов: {scope!r}")
        return scope

    def list(self, scope: str) -> dict[str, dict[str, Any]]:
        scope = self._require_scope(scope)
        with self._lock:
            return {
                name: dict(values)
                for name, values in self._data.get(scope, {}).items()
            }

    def save(self, scope: str, name: str, values: dict[str, Any]) -> dict[str, Any]:
        scope = self._require_scope(scope)
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("укажите имя пресета")
        if len(clean_name) > 80:
            raise ValueError("имя пресета слишком длинное (максимум 80 символов)")
        if not isinstance(values, dict):
            raise ValueError("настройки пресета должны быть объектом")
        with self._lock:
            self._data.setdefault(scope, {})[clean_name] = dict(values)
            self._write()
            return {clean_name: dict(values)}

    def delete(self, scope: str, name: str) -> bool:
        scope = self._require_scope(scope)
        clean_name = str(name or "").strip()
        with self._lock:
            presets = self._data.get(scope, {})
            if clean_name not in presets:
                return False
            del presets[clean_name]
            self._write()
            return True
