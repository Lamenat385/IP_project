"""Background subprocess jobs with live logs, cancellation and persistence.

The dashboard never calls the other modules' Python code directly for long
operations.  Instead each action is translated into a normal CLI command and
run as a subprocess, with its combined stdout/stderr streamed into a log file
under ``module_web/data/jobs/``.  The HTTP layer polls the job state and shows
the log tail in the UI.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

_TERMINAL_STATUSES = {
    "succeeded",
    "failed",
    "cancelled",
    "interrupted",
}
_ACTIVE_STATUSES = {"queued", "running"}


class JobConflictError(RuntimeError):
    """Raised when a job is started while another job is still active."""

    def __init__(self, active_job: dict[str, Any]) -> None:
        self.active_job = dict(active_job)
        label = active_job.get("label") or "задание"
        job_id = active_job.get("id") or ""
        super().__init__(
            f"Уже выполняется задание «{label}» ({job_id}). "
            "Дождитесь его завершения или остановите его в блоке «Выполнение»."
        )


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def format_argv(argv: Sequence[Any]) -> str:
    """Human-readable command line preview (Windows-style quoting)."""

    parts: list[str] = []
    for raw in argv:
        text = str(raw)
        if not text:
            parts.append('""')
        elif any(ch.isspace() or ch in '"&|<>^()%!' for ch in text):
            parts.append('"' + text.replace('"', '\\"') + '"')
        else:
            parts.append(text)
    return " ".join(parts)


def _read_text_tail(path: Path, lines: int) -> str:
    if lines <= 0 or not path.exists():
        return ""
    max_bytes = 128 * 1024
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(-max_bytes, os.SEEK_END)
            data = handle.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    split = text.splitlines()
    if size > max_bytes and split:
        # The first line may be cut in the middle when reading from the tail.
        split = split[1:]
    return "\n".join(split[-lines:])


class JobManager:
    """Run CLI commands sequentially in background threads."""

    def __init__(self, data_dir: Path, *, max_jobs_in_memory: int = 100) -> None:
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._cancelled: set[str] = set()
        self._threads: dict[str, threading.Thread] = {}
        self._max_jobs = max_jobs_in_memory
        self._load_existing()

    # ------------------------------------------------------------------ load
    def _load_existing(self) -> None:
        stale = False
        for meta_path in sorted(self.jobs_dir.glob("*.json")):
            try:
                job = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(job, dict) or not job.get("id"):
                continue
            if job.get("status") in _ACTIVE_STATUSES:
                job["status"] = "interrupted"
                job["finished_at"] = job.get("finished_at") or _now_iso()
                job["error"] = "сервер был перезапущен во время выполнения задания"
                for step in job.get("steps", []):
                    if step.get("status") in _ACTIVE_STATUSES:
                        step["status"] = "interrupted"
                stale = True
            job.setdefault("steps", [])
            job.setdefault("meta", {})
            # Older saved jobs may not have log_file in the expected form.
            log_file = Path(job.get("log_file") or (self.jobs_dir / f"{job['id']}.log"))
            job["log_file"] = str(log_file)
            self._jobs[str(job["id"])] = job
            if stale:
                self._persist(job)
                stale = False
        # Keep memory bounded while preserving the newest jobs.
        if len(self._jobs) > self._max_jobs:
            ordered = sorted(
                self._jobs.values(), key=lambda item: item.get("created_at", "")
            )
            for old in ordered[: len(self._jobs) - self._max_jobs]:
                if old.get("status") in _TERMINAL_STATUSES:
                    self._jobs.pop(old["id"], None)

    # ------------------------------------------------------------- persistence
    def _persist(self, job: dict[str, Any]) -> None:
        meta_path = self.jobs_dir / f"{job['id']}.json"
        public = self._public(job)
        payload = json.dumps(public, ensure_ascii=False, indent=2)
        try:
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{meta_path.name}.", suffix=".tmp", dir=str(self.jobs_dir)
            )
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, meta_path)
            except BaseException:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
                raise
        except OSError:
            pass

    @staticmethod
    def _public(job: dict[str, Any]) -> dict[str, Any]:
        steps = []
        for step in job.get("steps", []):
            item = {
                "name": step.get("name", ""),
                "status": step.get("status", "queued"),
                "returncode": step.get("returncode"),
            }
            if step.get("display"):
                item["display"] = step["display"]
            steps.append(item)
        return {
            "id": job["id"],
            "label": job.get("label", ""),
            "tab": job.get("tab", ""),
            "kind": job.get("kind", "run"),
            "status": job.get("status", "queued"),
            "created_at": job.get("created_at", ""),
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "duration_s": job.get("duration_s"),
            "returncode": job.get("returncode"),
            "current_step": job.get("current_step", 0),
            "steps": steps,
            "meta": job.get("meta", {}),
            "error": job.get("error"),
            "log_file": job.get("log_file", ""),
        }

    # ------------------------------------------------------------------ logs
    def _append_line(self, job: dict[str, Any], line: str) -> None:
        try:
            with open(job["log_file"], "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ start
    def start(
        self,
        *,
        label: str,
        tab: str,
        kind: str,
        steps: Sequence[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not steps:
            raise ValueError("задание не содержит шагов")
        normalized: list[dict[str, Any]] = []
        for index, raw in enumerate(steps):
            argv = raw.get("argv")
            if not argv or not isinstance(argv, (list, tuple)):
                raise ValueError(f"шаг {index + 1}: не задана команда")
            argv_list = [str(item) for item in argv]
            cwd = str(raw.get("cwd") or os.getcwd())
            env = {str(k): str(v) for k, v in (raw.get("env") or {}).items()}
            normalized.append(
                {
                    "name": str(raw.get("name") or f"Шаг {index + 1}"),
                    "argv": argv_list,
                    "display": format_argv(argv_list),
                    "cwd": cwd,
                    "env": env,
                    "status": "queued",
                    "returncode": None,
                }
            )

        with self._lock:
            active = next(
                (
                    job
                    for job in self._jobs.values()
                    if job.get("status") in _ACTIVE_STATUSES
                ),
                None,
            )
            if active is not None:
                raise JobConflictError(self._public(active))
            created = _now_iso()
            base_id = datetime.now().strftime("%Y%m%d-%H%M%S")
            job_id = f"{base_id}-{uuid.uuid4().hex[:4]}"
            while job_id in self._jobs:
                job_id = f"{base_id}-{uuid.uuid4().hex[:4]}"
            log_file = self.jobs_dir / f"{job_id}.log"
            job: dict[str, Any] = {
                "id": job_id,
                "label": str(label or tab or "Задание"),
                "tab": str(tab or ""),
                "kind": str(kind or "run"),
                "status": "queued",
                "created_at": created,
                "started_at": None,
                "finished_at": None,
                "duration_s": None,
                "returncode": None,
                "current_step": 0,
                "steps": normalized,
                "meta": dict(meta or {}),
                "error": None,
                "log_file": str(log_file),
            }
            try:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                log_file.write_text("", encoding="utf-8")
            except OSError:
                pass
            self._jobs[job_id] = job
            self._persist(job)
            thread = threading.Thread(
                target=self._run,
                args=(job_id,),
                name=f"web-job-{job_id}",
                daemon=True,
            )
            self._threads[job_id] = thread
            thread.start()
            return self._public(job)

    # ------------------------------------------------------------------ worker
    def _set_job(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(changes)
            self._persist(job)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "running"
            job["started_at"] = _now_iso()
            self._persist(job)
            steps = job["steps"]
        started = time.monotonic()
        self._append_line(job, f"=== {job['label']} ===")
        self._append_line(job, f"job: {job_id} | created: {job['created_at']}")
        final_status = "failed"
        final_rc: int | None = None
        error_message: str | None = None

        try:
            for index, step in enumerate(steps):
                if self._is_cancelled(job_id):
                    break
                with self._lock:
                    job["current_step"] = index
                    step["status"] = "running"
                    self._persist(job)
                total = len(steps)
                self._append_line(job, "")
                self._append_line(job, f">>> Шаг {index + 1}/{total}: {step['name']}")
                self._append_line(job, f"$ {step['display']}")

                if self._is_cancelled(job_id):
                    step["status"] = "cancelled"
                    break

                env = os.environ.copy()
                env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
                env.update(step.get("env") or {})
                kwargs: dict[str, Any] = {
                    "cwd": step["cwd"],
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "bufsize": 1,
                    "env": env,
                }
                if os.name == "nt":
                    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    if flags:
                        kwargs["creationflags"] = flags
                else:
                    kwargs["start_new_session"] = True

                try:
                    proc = subprocess.Popen(step["argv"], **kwargs)
                except OSError as exc:
                    step["status"] = "failed"
                    step["returncode"] = None
                    error_message = f"не удалось запустить команду: {exc}"
                    self._append_line(job, f"[ошибка запуска] {error_message}")
                    break

                with self._lock:
                    self._procs[job_id] = proc
                    # The cancel request may arrive between the check above
                    # and Popen(); kill the just-started child immediately.
                    cancelled_before_spawn = job_id in self._cancelled
                if cancelled_before_spawn:
                    self._terminate_process(proc)
                try:
                    if proc.stdout is not None:
                        for raw_line in proc.stdout:
                            line = raw_line.rstrip("\r\n")
                            self._append_line(job, line)
                    returncode = proc.wait()
                except Exception as exc:  # noqa: BLE001 - never lose the job
                    self._terminate_process(proc)
                    returncode = proc.poll()
                    self._append_line(job, f"[ошибка чтения вывода] {exc!r}")
                finally:
                    with self._lock:
                        self._procs.pop(job_id, None)

                with self._lock:
                    step["returncode"] = returncode

                if self._is_cancelled(job_id):
                    step["status"] = "cancelled"
                    final_rc = returncode
                    break
                if returncode != 0:
                    step["status"] = "failed"
                    final_status = "failed"
                    final_rc = returncode
                    break
                step["status"] = "succeeded"
                final_status = "succeeded"
                final_rc = 0

            if self._is_cancelled(job_id):
                final_status = "cancelled"

            # Mark the steps that never ran.
            with self._lock:
                for step in steps:
                    if step.get("status") in (None, "queued", "running"):
                        if final_status == "cancelled":
                            step["status"] = "cancelled" if step.get("status") == "running" else "skipped"
                        elif step.get("status") == "running":
                            step["status"] = "failed"
                        else:
                            step["status"] = "skipped"
                if final_status == "succeeded" and any(
                    s.get("status") not in ("succeeded",) for s in steps
                ):
                    final_status = "failed"
                job["status"] = final_status
                job["returncode"] = final_rc
                job["finished_at"] = _now_iso()
                job["duration_s"] = round(time.monotonic() - started, 2)
                if error_message:
                    job["error"] = error_message
                self._persist(job)

            elapsed = job["duration_s"]
            if final_status == "succeeded":
                self._append_line(job, f"\n--- Задание завершено успешно за {elapsed} с ---")
            elif final_status == "cancelled":
                self._append_line(job, f"\n--- Задание остановлено пользователем ({elapsed} с) ---")
            else:
                self._append_line(
                    job,
                    f"\n--- Задание завершилось с ошибкой (код {final_rc}) за {elapsed} с ---",
                )
        except Exception as exc:  # noqa: BLE001 - defensive worker guard
            self._append_line(job, f"\n[внутренняя ошибка задания] {exc!r}\n")
            self._set_job(
                job_id,
                status="failed",
                returncode=None,
                error=f"внутренняя ошибка: {exc!r}",
                finished_at=_now_iso(),
                duration_s=round(time.monotonic() - started, 2),
            )
        finally:
            with self._lock:
                self._cancelled.discard(job_id)
                self._threads.pop(job_id, None)

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                return
            except Exception:  # noqa: BLE001 - fall back to terminate()
                pass
            try:
                proc.terminate()
            except OSError:
                pass
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancelled

    # ------------------------------------------------------------------ query
    def get(self, job_id: str, *, tail: int = 400) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            public = self._public(job)
        log_path = Path(public["log_file"]) if public.get("log_file") else None
        public["log_tail"] = _read_text_tail(log_path, tail) if log_path else ""
        try:
            public["log_size"] = log_path.stat().st_size if log_path else 0
        except OSError:
            public["log_size"] = 0
        return public

    def list(self, *, tab: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        if tab:
            jobs = [job for job in jobs if job.get("tab") == tab]
        jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return [self._public(job) for job in jobs[: max(0, int(limit))]]

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] in _TERMINAL_STATUSES:
                return self._public(job)
            self._cancelled.add(job_id)
            proc = self._procs.get(job_id)
            queued = job["status"] == "queued"
            if queued and proc is None:
                job["status"] = "cancelled"
                job["finished_at"] = _now_iso()
                job["duration_s"] = 0.0
                for step in job["steps"]:
                    if step.get("status") == "queued":
                        step["status"] = "skipped"
                self._persist(job)
                self._append_line(job, "--- Задание отменено до запуска ---")
                return self._public(job)
        if proc is not None and proc.poll() is None:
            self._terminate_process(proc)
        with self._lock:
            job = self._jobs.get(job_id)
            return self._public(job) if job is not None else {}

    def wait(self, job_id: str, *, timeout: float = 10.0, poll: float = 0.02) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    raise KeyError(job_id)
                status = job.get("status")
                if status not in _ACTIVE_STATUSES:
                    return self._public(job)
            if time.monotonic() >= deadline:
                return self.get(job_id)
            time.sleep(poll)

    def shutdown(self, *, timeout: float = 3.0) -> None:
        active = [
            job["id"]
            for job in self.list(limit=self._max_jobs)
            if job.get("status") in _ACTIVE_STATUSES
        ]
        for job_id in active:
            try:
                self.cancel(job_id)
            except KeyError:
                pass
        deadline = time.monotonic() + timeout
        for job_id in active:
            thread = self._threads.get(job_id)
            if thread is not None:
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(remaining)
