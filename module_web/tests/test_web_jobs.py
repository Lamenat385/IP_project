from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from source.web.jobs import JobConflictError, JobManager, format_argv


def _echo_step(message: str, *, name: str = "echo", cwd: Path | str = ".") -> dict:
    return {
        "name": name,
        "argv": [sys.executable, "-c", f"print({message!r}, flush=True)"],
        "cwd": str(cwd),
    }


def test_format_argv_quoting():
    assert format_argv(["python", "run.py", "--flag", "value"]) == "python run.py --flag value"
    assert format_argv(["cmd", "with space", 'quo"te', ""]) == 'cmd "with space" "quo\\"te" ""'


def test_successful_job_streams_log(tmp_path):
    manager = JobManager(tmp_path)
    job = manager.start(
        label="echo test",
        tab="searcher",
        kind="run",
        steps=[
            {
                "name": "Печать",
                "argv": [
                    sys.executable,
                    "-c",
                    "print('первая строка'); print('вторая строка')",
                ],
                "cwd": str(tmp_path),
            }
        ],
        meta={"foo": "bar"},
    )
    assert job["status"] in ("queued", "running", "succeeded")
    done = manager.wait(job["id"], timeout=10)
    assert done["status"] == "succeeded"
    assert done["returncode"] == 0
    assert done["label"] == "echo test"
    assert done["meta"] == {"foo": "bar"}
    assert done["duration_s"] is not None and done["duration_s"] >= 0
    assert done["steps"][0]["status"] == "succeeded"
    assert "--" not in done["steps"][0]["display"] or True  # display is populated
    assert done["steps"][0]["display"]

    full = manager.get(job["id"], tail=100)
    assert "первая строка" in full["log_tail"]
    assert "вторая строка" in full["log_tail"]
    assert "Задание завершено успешно" in full["log_tail"]
    tail = manager.get(job["id"], tail=2)["log_tail"]
    assert tail.splitlines()[-1].startswith("--- Задание завершено успешно")
    assert "первая строка" not in tail

    listed = manager.list(tab="searcher")
    assert [item["id"] for item in listed] == [job["id"]]
    assert manager.list(tab="db") == []
    with pytest.raises(KeyError):
        manager.get("missing")
    manager.shutdown()


def test_chain_and_failure_stops_next_step(tmp_path):
    manager = JobManager(tmp_path)
    marker = tmp_path / "marker.txt"
    job = manager.start(
        label="chain",
        tab="journal",
        kind="both",
        steps=[
            _echo_step("step one", name="1", cwd=tmp_path),
            {
                "name": "2",
                "argv": [
                    sys.executable,
                    "-c",
                    f"from pathlib import Path; Path({str(marker)!r}).write_text('x'); print('step two')",
                ],
                "cwd": str(tmp_path),
            },
        ],
    )
    done = manager.wait(job["id"], timeout=10)
    assert done["status"] == "succeeded"
    assert [step["status"] for step in done["steps"]] == ["succeeded", "succeeded"]
    assert marker.exists()
    log = manager.get(job["id"])["log_tail"]
    assert ">>> Шаг 1/2: 1" in log and ">>> Шаг 2/2: 2" in log

    fail_marker = tmp_path / "should_not_exist.txt"
    failed = manager.start(
        label="failing chain",
        tab="journal",
        kind="both",
        steps=[
            {
                "name": "bad",
                "argv": [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"],
                "cwd": str(tmp_path),
            },
            {
                "name": "never",
                "argv": [
                    sys.executable,
                    "-c",
                    f"from pathlib import Path; Path({str(fail_marker)!r}).write_text('x'); print('nope')",
                ],
                "cwd": str(tmp_path),
            },
        ],
    )
    done_failed = manager.wait(failed["id"], timeout=10)
    assert done_failed["status"] == "failed"
    assert done_failed["returncode"] == 3
    assert [step["status"] for step in done_failed["steps"]] == ["failed", "skipped"]
    assert done_failed["steps"][0]["returncode"] == 3
    assert not fail_marker.exists()
    log = manager.get(failed["id"])["log_tail"]
    assert "boom" in log
    assert "код 3" in log

    spawn_error = manager.start(
        label="spawn error",
        tab="db",
        kind="run",
        steps=[{"name": "missing binary", "argv": ["definitely-no-such-binary-xyz"], "cwd": str(tmp_path)}],
    )
    done_error = manager.wait(spawn_error["id"], timeout=10)
    assert done_error["status"] == "failed"
    assert done_error["returncode"] is None
    assert "не удалось запустить" in (done_error["error"] or "")
    assert "ошибка запуска" in manager.get(spawn_error["id"])["log_tail"]

    with pytest.raises(ValueError):
        manager.start(label="empty", tab="db", kind="run", steps=[])
    manager.shutdown()


def test_cancel_running_job(tmp_path):
    manager = JobManager(tmp_path)
    job = manager.start(
        label="sleep",
        tab="db",
        kind="run",
        steps=[
            {
                "name": "long",
                "argv": [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(60)"],
                "cwd": str(tmp_path),
            }
        ],
    )
    # wait until the process actually started and printed
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        current = manager.get(job["id"])
        if current["status"] == "running" and "started" in current["log_tail"]:
            break
        time.sleep(0.05)
    else:
        pytest.fail("job did not start in time")

    started = time.monotonic()
    manager.cancel(job["id"])
    done = manager.wait(job["id"], timeout=12)
    elapsed = time.monotonic() - started
    assert done["status"] == "cancelled"
    assert elapsed < 12
    assert done["steps"][0]["status"] == "cancelled"
    log = manager.get(job["id"])["log_tail"]
    assert "остановлено пользователем" in log

    # idempotent cancel of terminal job
    again = manager.cancel(job["id"])
    assert again["status"] == "cancelled"
    with pytest.raises(KeyError):
        manager.cancel("missing")

    # manager still works afterwards
    next_job = manager.start(
        label="after cancel", tab="db", kind="run", steps=[_echo_step("ok", cwd=tmp_path)]
    )
    assert manager.wait(next_job["id"], timeout=10)["status"] == "succeeded"
    manager.shutdown()


def test_second_job_is_rejected_while_active(tmp_path):
    manager = JobManager(tmp_path)
    first = manager.start(
        label="long job",
        tab="journal",
        kind="cleanup",
        steps=[
            {
                "name": "sleep",
                "argv": [sys.executable, "-c", "import time; print('working', flush=True); time.sleep(60)"],
                "cwd": str(tmp_path),
            }
        ],
    )
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        current = manager.get(first["id"])
        if current["status"] == "running" and "working" in current["log_tail"]:
            break
        time.sleep(0.05)
    else:
        pytest.fail("first job did not start")

    with pytest.raises(JobConflictError) as excinfo:
        manager.start(
            label="second job",
            tab="db",
            kind="build",
            steps=[_echo_step("should not run", cwd=tmp_path)],
        )
    assert excinfo.value.active_job["id"] == first["id"]
    assert "long job" in str(excinfo.value)
    assert manager.list(limit=10)[0]["id"] == first["id"] and len(manager.list(limit=10)) == 1

    manager.cancel(first["id"])
    assert manager.wait(first["id"], timeout=12)["status"] == "cancelled"
    second = manager.start(
        label="after cancel", tab="db", kind="build", steps=[_echo_step("ok", cwd=tmp_path)]
    )
    assert manager.wait(second["id"], timeout=10)["status"] == "succeeded"
    manager.shutdown()


def test_persistence_and_stale_jobs(tmp_path):
    manager = JobManager(tmp_path)
    job = manager.start(
        label="persisted", tab="searcher", kind="run", steps=[_echo_step("saved", cwd=tmp_path)]
    )
    assert manager.wait(job["id"], timeout=10)["status"] == "succeeded"
    meta_file = tmp_path / "jobs" / f"{job['id']}.json"
    assert meta_file.exists()
    saved = json.loads(meta_file.read_text(encoding="utf-8"))
    assert saved["id"] == job["id"] and saved["status"] == "succeeded"
    assert "log_tail" not in saved
    manager.shutdown()

    reloaded = JobManager(tmp_path)
    listed = reloaded.list(tab="searcher")
    assert listed[0]["id"] == job["id"] and listed[0]["status"] == "succeeded"
    assert "saved" in reloaded.get(job["id"])["log_tail"]
    reloaded.shutdown()

    # simulate a job left running by a crashed server
    stale_id = "stale-job-1"
    stale_meta = {
        "id": stale_id,
        "label": "stale",
        "tab": "db",
        "kind": "run",
        "status": "running",
        "created_at": "2026-01-01T00:00:00Z",
        "started_at": "2026-01-01T00:00:01Z",
        "finished_at": None,
        "duration_s": None,
        "returncode": None,
        "current_step": 0,
        "steps": [{"name": "step", "status": "running", "returncode": None}],
        "meta": {},
        "error": None,
        "log_file": str(tmp_path / "jobs" / f"{stale_id}.log"),
    }
    (tmp_path / "jobs" / f"{stale_id}.json").write_text(
        json.dumps(stale_meta), encoding="utf-8"
    )
    third = JobManager(tmp_path)
    stale = third.get(stale_id)
    assert stale["status"] == "interrupted"
    assert stale["steps"][0]["status"] == "interrupted"
    assert "перезапущен" in stale["error"]
    assert json.loads((tmp_path / "jobs" / f"{stale_id}.json").read_text(encoding="utf-8"))["status"] == "interrupted"
    third.shutdown()
