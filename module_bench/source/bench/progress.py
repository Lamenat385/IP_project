"""Процентный прогресс длительных прогонов бенчмарка.

Печатает строку после каждого обработанного задания/оценки (процент по
конфигурации и общий процент, прошедшее время и оценка оставшегося) и
атомарно обновляет ``progress.json`` в каталоге прогона, чтобы прогресс
можно было отслеживать из другого процесса.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO


def format_duration(seconds: float) -> str:
    """Человекочитаемая длительность: ``12.3 с`` / ``3 мин 05 с`` / ``1 ч 02 мин``."""

    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f} с"
    total = int(round(seconds))
    minutes, sec = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} мин {sec:02d} с"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} ч {minutes:02d} мин"


def format_clock(seconds: float) -> str:
    """Компактные часы: ``mm:ss`` или ``h:mm:ss``."""

    total = max(0, int(round(float(seconds))))
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{sec:02d}"
    return f"{minutes}:{sec:02d}"


class ProgressTracker:
    """Счётчик прогресса фазы (``run`` / ``judge``) для одной команды CLI."""

    def __init__(
        self,
        out_dir: str | Path,
        phase: str,
        total: int,
        *,
        stream: TextIO | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.phase = phase
        self.total = max(0, int(total))
        self.done = 0
        self.started = time.perf_counter()
        self.stream = stream if stream is not None else sys.stdout
        self.last_config = ""
        self.last_config_done = 0
        self.last_config_total = 0
        self.last_task_id = ""
        self.last_duration_s: float | None = None

    @property
    def percent(self) -> float:
        if self.total <= 0:
            return 100.0 if self.done > 0 or self.total == 0 else 0.0
        return min(100.0, 100.0 * self.done / self.total)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def eta(self) -> float | None:
        if self.done <= 0 or self.done >= self.total:
            return 0.0 if self.total and self.done >= self.total else None
        rate = self.elapsed / self.done
        return rate * (self.total - self.done)

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._emit(
            config="",
            config_done=0,
            config_total=0,
            task_id="",
            status="started",
            duration_s=None,
        )

    def update(
        self,
        *,
        config: str = "",
        config_done: int = 0,
        config_total: int = 0,
        task_id: str = "",
        status: str = "ok",
        duration_s: float | None = None,
    ) -> None:
        self.done += 1
        self.last_config = config
        self.last_config_done = config_done
        self.last_config_total = config_total
        self.last_task_id = task_id
        self.last_duration_s = duration_s
        self._emit(
            config=config,
            config_done=config_done,
            config_total=config_total,
            task_id=task_id,
            status=status,
            duration_s=duration_s,
        )

    def finish(self) -> None:
        self._emit(
            config=self.last_config,
            config_done=self.last_config_done,
            config_total=self.last_config_total,
            task_id="",
            status="finished",
            duration_s=None,
            label="итог",
        )

    def _line(
        self,
        *,
        config: str,
        config_done: int,
        config_total: int,
        task_id: str,
        status: str,
        duration_s: float | None,
        label: str = "",
    ) -> str:
        overall = f"[{self.phase} {self.percent:5.1f}%]"
        parts: list[str] = []
        if label:
            parts.append(label)
        if config:
            cfg_pct = 100.0 * config_done / config_total if config_total else 0.0
            parts.append(f"{config} {config_done}/{config_total} ({cfg_pct:4.1f}%)")
        if task_id:
            parts.append(task_id)
        display_status = {"started": "старт", "finished": "готово"}.get(status, status)
        status_part = display_status
        if duration_s is not None:
            status_part += f" {format_duration(duration_s)}"
        if status_part:
            parts.append(status_part)
        parts.append(f"всего {self.done}/{self.total}")
        if status != "started":
            parts.append(f"прошло {format_clock(self.elapsed)}")
        if status not in ("started", "finished"):
            eta = self.eta
            if eta is not None:
                parts.append(f"осталось ~{format_clock(eta)}")
        return f"{overall} " + " | ".join(parts)

    def _emit(
        self,
        *,
        config: str,
        config_done: int,
        config_total: int,
        task_id: str,
        status: str,
        duration_s: float | None,
        label: str = "",
    ) -> None:
        line = self._line(
            config=config,
            config_done=config_done,
            config_total=config_total,
            task_id=task_id,
            status=status,
            duration_s=duration_s,
            label=label,
        )
        try:
            print(line, file=self.stream, flush=True)
        except UnicodeEncodeError:  # pragma: no cover - консоль без UTF-8
            print(line.encode("ascii", "replace").decode("ascii"), file=self.stream, flush=True)
        self._write_state(
            config=config,
            config_done=config_done,
            config_total=config_total,
            task_id=task_id,
            status=status,
            duration_s=duration_s,
        )

    def _write_state(
        self,
        *,
        config: str,
        config_done: int,
        config_total: int,
        task_id: str,
        status: str,
        duration_s: float | None,
    ) -> None:
        payload: dict[str, Any] = {
            "phase": self.phase,
            "status": status,
            "percent": round(self.percent, 2),
            "done": self.done,
            "total": self.total,
            "config": config,
            "config_done": config_done,
            "config_total": config_total,
            "config_percent": round(100.0 * config_done / config_total, 2) if config_total else 0.0,
            "task_id": task_id,
            "last_duration_s": round(duration_s, 2) if duration_s is not None else None,
            "elapsed_s": round(self.elapsed, 2),
            "eta_s": round(self.eta, 2) if self.eta is not None else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / "progress.json"
        temp = self.out_dir / ".progress.json.tmp"
        try:
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.replace(target)
        except OSError:  # pragma: no cover - запись прогресса не должна ломать прогон
            pass
