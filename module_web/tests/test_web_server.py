from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import pytest

from source.web import workspace
from source.web.jobs import JobConflictError
from source.web.server import WebApp, create_server


def _request(port: int, method: str, path: str, body=None, *, raw_body: bytes | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    request_headers = dict(headers or {})
    data = raw_body
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=data, headers=request_headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
    finally:
        conn.close()


def _json(port: int, method: str, path: str, body=None, **kwargs):
    status, headers, raw = _request(port, method, path, body, **kwargs)
    payload = json.loads(raw.decode("utf-8")) if raw else None
    return status, payload, headers


@pytest.fixture
def server(tmp_path, make_kb, monkeypatch):
    ws_root = tmp_path / "workspace"
    monkeypatch.setenv("IP_WORKSPACE_DIR", str(ws_root))
    workspace.ensure(ws_root)
    db = make_kb(
        tmp_path / "data" / "knowledge.db",
        nodes=[
            {"node_id": 1, "parent_id": None, "title": "Корпус", "summary": "root"},
            {
                "node_id": 2,
                "parent_id": 1,
                "title": "Матрицы",
                "summary": "Линейная алгебра",
                "keywords": ["матрицы"],
            },
            {"node_id": 3, "parent_id": 2, "title": "Операции", "summary": "умножение", "keywords": ["умножение"]},
        ],
        records=[
            {
                "uid": "u1",
                "label": "закон",
                "summary": "Умножение матриц",
                "text": "Произведение матриц.",
                "node_id": 3,
            }
        ],
        occurrences=[
            {
                "journal_id": 1,
                "source_id": "E1",
                "uid": "u1",
                "doc": "doc.pdf",
                "block_id": "B1",
                "heading_path": ["Глава"],
            }
        ],
    )
    app = WebApp(data_dir=tmp_path / "webdata", llm_url="http://127.0.0.1:1")
    httpd = create_server("127.0.0.1", 0, app=app)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield {"port": port, "app": app, "db": db, "tmp": tmp_path}
    finally:
        httpd.shutdown()
        httpd.server_close()
        app.jobs.shutdown()


def test_static_files_and_index(server):
    port = server["port"]
    status, headers, raw = _request(port, "GET", "/")
    assert status == 200
    assert headers["content-type"].startswith("text/html")
    html = raw.decode("utf-8")
    assert "IP Project" in html and "/static/js/app.js" in html and "main-tabs" in html

    for path, mime_part, needle in (
        ("/static/styles.css", "text/css", ":root"),
        ("/static/js/app.js", "text/javascript", "initSearcherTab"),
        ("/static/js/tab-db.js", "text/javascript", "initDbTab"),
        ("/static/js/charts.js", "text/javascript", "renderDonut"),
    ):
        status, headers, raw = _request(port, "GET", path)
        assert status == 200, path
        assert mime_part in headers["content-type"]
        assert needle in raw.decode("utf-8")

    status, headers, raw = _request(port, "GET", "/favicon.ico")
    assert status == 204 and raw == b""

    # traversal / unknown paths
    status, payload, _ = _json(port, "GET", "/static/%2e%2e/app.py")
    assert status == 404 and "error" in payload
    status, payload, _ = _json(port, "GET", "/api/nope")
    assert status == 404 and "error" in payload
    status, payload, _ = _json(port, "GET", "/nothing")
    assert status == 404 and "error" in payload


def test_schemas_and_status(server):
    port = server["port"]
    for path, scope in (
        ("/api/searcher/schema", "searcher"),
        ("/api/cleanup/schema", "cleanup"),
        ("/api/journal/schema", "journal"),
        ("/api/kb/schema", "kb"),
    ):
        status, payload, _ = _json(port, "GET", path)
        assert status == 200 and payload["scope"] == scope
        assert payload["groups"] and payload["defaults"]

    status, payload, _ = _json(port, "GET", "/api/status?llm_url=" + quote("http://127.0.0.1:1"))
    assert status == 200
    assert payload["llm"]["online"] is False
    assert payload["llm"]["error"]
    assert set(payload["modules"]) == {"searcher", "pdf2md", "db_maker"}
    assert payload["modules"]["searcher"]["has_venv"] in (True, False)


def test_searcher_overview_themes_and_validation(server):
    port = server["port"]
    tmp: Path = server["tmp"]
    themes_file = tmp / "themes.txt"
    status, payload, _ = _json(
        port, "PUT", "/api/searcher/themes", {"file": str(themes_file), "themes": ["математика", "математика", " физика "]}
    )
    assert status == 200
    assert payload["themes"] == ["математика", "физика"]
    assert payload["count"] == 2
    assert themes_file.read_text(encoding="utf-8") == "математика\nфизика\n"

    status, payload, _ = _json(port, "GET", "/api/searcher/themes?file=" + quote(str(themes_file)))
    assert status == 200 and payload["themes"] == ["математика", "физика"] and payload["exists"] is True

    status, payload, _ = _json(
        port,
        "GET",
        "/api/searcher/overview?themes_file=" + quote(str(themes_file)) + "&download_dir=" + quote(str(tmp / "dl")) + "&log_dir=" + quote(str(tmp / "logs")),
    )
    assert status == 200
    assert payload["themes"]["count"] == 2
    assert payload["downloads"]["count"] == 0
    assert payload["runs"] == []

    status, payload, _ = _json(port, "POST", "/api/searcher/run", {"settings": {"batch_min": 0}})
    assert status == 400 and "error" in payload

    empty_themes = tmp / "empty_themes.txt"
    empty_themes.write_text("# only comments\n", encoding="utf-8")
    status, payload, _ = _json(
        port,
        "POST",
        "/api/searcher/run",
        {"settings": {"themes_file": str(empty_themes), "dry_run": True}},
    )
    assert status == 400 and "пуст" in payload["error"]

    status, payload, _ = _json(port, "GET", "/api/searcher/runs/does_not_exist?log_dir=" + quote(str(tmp / "logs")))
    assert status == 404


def test_kb_analytics_search_and_viewers(server):
    port = server["port"]
    db = server["db"]
    q = quote(str(db))

    status, payload, _ = _json(port, "GET", "/api/kb/databases")
    assert status == 200
    assert payload["default_db"].endswith("knowledge.db")
    assert "journals" in payload

    status, payload, _ = _json(port, "GET", f"/api/kb/analytics?db={q}")
    assert status == 200
    assert payload["overview"]["records"] == 1
    assert payload["overview"]["nodes"] == 3
    assert payload["overview"]["top_topics"] == 1
    assert [node["node_id"] for node in payload["nodes"]] == [1, 2, 3]
    assert payload["top_topics"][0]["title"] == "Матрицы"
    assert payload["check"]["ok"] is True

    status, payload, _ = _json(port, "GET", f"/api/kb/check?db={q}")
    assert status == 200 and payload["ok"] is True and payload["issues"] == []

    status, payload, _ = _json(port, "GET", f"/api/kb/search?db={q}&query={quote('умнож')}&limit=10")
    assert status == 200
    assert [node["node_id"] for node in payload["nodes"]] == [3]
    assert [record["uid"] for record in payload["records"]] == ["u1"]

    status, payload, _ = _json(port, "GET", f"/api/kb/search?db={q}&query={quote('умнож')}&label={quote('факт')}")
    assert status == 200 and payload["records"] == []
    status, payload, _ = _json(port, "GET", f"/api/kb/search?db={q}&query={quote('умнож')}&label=bogus")
    assert status == 400
    status, payload, _ = _json(port, "GET", f"/api/kb/search?db={q}&query=")
    assert status == 400

    status, payload, _ = _json(port, "GET", f"/api/kb/node?db={q}&id=3")
    assert status == 200
    assert payload["node"]["title"] == "Операции"
    assert [item["title"] for item in payload["path"]] == ["Корпус", "Матрицы", "Операции"]
    assert [record["uid"] for record in payload["records"]] == ["u1"]

    status, payload, _ = _json(port, "GET", f"/api/kb/node?db={q}&id=999")
    assert status == 404
    status, payload, _ = _json(port, "GET", f"/api/kb/node?db={q}")
    assert status == 400

    status, payload, _ = _json(port, "GET", f"/api/kb/record?db={q}&uid=u1")
    assert status == 200
    assert payload["record"]["label"] == "закон"
    assert payload["node"]["node_id"] == 3
    assert payload["occurrences"][0]["doc"] == "doc.pdf"
    assert payload["occurrences"][0]["heading_path"] == ["Глава"]
    status, payload, _ = _json(port, "GET", f"/api/kb/record?db={q}&uid=missing")
    assert status == 404
    status, payload, _ = _json(port, "GET", f"/api/kb/record?db={q}")
    assert status == 400

    missing = quote(str(server["tmp"] / "missing.db"))
    status, payload, _ = _json(port, "GET", f"/api/kb/analytics?db={missing}")
    assert status == 404 and "не найдена" in payload["error"]
    status, payload, _ = _json(port, "GET", f"/api/kb/check?db={missing}")
    assert status == 404


def test_presets_api(server):
    port = server["port"]
    status, payload, _ = _json(port, "GET", "/api/presets?scope=searcher")
    assert status == 200 and payload["presets"] == {}
    status, payload, _ = _json(port, "GET", "/api/presets")
    assert status == 400
    status, payload, _ = _json(port, "GET", "/api/presets?scope=bogus")
    assert status == 400

    status, payload, _ = _json(
        port, "POST", "/api/presets", {"scope": "cleanup", "name": "мой", "values": {"ocr": "always"}}
    )
    assert status == 200 and payload["presets"] == {"мой": {"ocr": "always"}}
    status, payload, _ = _json(port, "POST", "/api/presets", {"scope": "cleanup", "name": "", "values": {}})
    assert status == 400

    status, payload, _ = _json(port, "GET", "/api/presets?scope=cleanup")
    assert status == 200 and set(payload["presets"]) == {"мой"}
    status, payload, _ = _json(
        port, "DELETE", "/api/presets?scope=cleanup&name=" + quote("мой")
    )
    assert status == 200 and payload["deleted"] is True and payload["presets"] == {}
    status, payload, _ = _json(port, "DELETE", "/api/presets?scope=cleanup&name=" + quote("мой"))
    assert status == 200 and payload["deleted"] is False
    status, payload, _ = _json(port, "DELETE", "/api/presets?scope=cleanup")
    assert status == 400


def test_jobs_api(server):
    port = server["port"]
    app: WebApp = server["app"]
    tmp = server["tmp"]

    job = app.jobs.start(
        label="api echo",
        tab="db",
        kind="test",
        steps=[
            {
                "name": "echo",
                "argv": [sys.executable, "-c", "print('hello api', flush=True)"],
                "cwd": str(tmp),
            }
        ],
    )
    done = app.jobs.wait(job["id"], timeout=10)
    assert done["status"] == "succeeded"

    status, payload, _ = _json(port, "GET", "/api/jobs?tab=db&limit=5")
    assert status == 200
    assert [item["id"] for item in payload["jobs"]] == [job["id"]]
    assert "log_tail" not in payload["jobs"][0]
    status, payload, _ = _json(port, "GET", "/api/jobs?limit=0")
    assert status == 400

    status, payload, _ = _json(port, "GET", f"/api/jobs/{job['id']}?tail=20")
    assert status == 200
    assert payload["job"]["status"] == "succeeded"
    assert "hello api" in payload["job"]["log_tail"]

    status, payload, _ = _json(port, "GET", "/api/jobs/missing-job")
    assert status == 404
    status, payload, _ = _json(port, "DELETE", f"/api/jobs/{job['id']}/cancel")
    assert status == 405

    # cancel a running job through the API
    sleep_job = app.jobs.start(
        label="sleep api",
        tab="searcher",
        kind="test",
        steps=[
            {
                "name": "sleep",
                "argv": [sys.executable, "-c", "import time; print('sleeping', flush=True); time.sleep(60)"],
                "cwd": str(tmp),
            }
        ],
    )
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        current = app.jobs.get(sleep_job["id"])
        if current["status"] == "running" and "sleeping" in current["log_tail"]:
            break
        time.sleep(0.05)
    else:
        pytest.fail("sleep job did not start")
    status, payload, _ = _json(port, "POST", f"/api/jobs/{sleep_job['id']}/cancel")
    assert status == 200
    cancelled = app.jobs.wait(sleep_job["id"], timeout=12)
    assert cancelled["status"] == "cancelled"
    status, payload, _ = _json(port, "POST", "/api/jobs/missing/cancel")
    assert status == 404


def test_invalid_requests_and_validation(server):
    port = server["port"]
    tmp = server["tmp"]

    status, payload, _ = _json(port, "POST", "/api/presets", raw_body=b"{bad json")
    assert status == 400 and "JSON" in payload["error"]
    status, payload, _ = _json(port, "POST", "/api/pipeline/run", [])
    assert status == 400
    status, payload, _ = _json(port, "POST", "/api/pipeline/run", {"mode": "nope"})
    assert status == 400 and "режим" in payload["error"].lower()
    status, payload, _ = _json(
        port,
        "POST",
        "/api/pipeline/run",
        {"mode": "cleanup", "cleanup": {"inputs": [str(tmp / "missing.pdf")]}},
    )
    assert status == 400 and "PDF" in payload["error"]
    status, payload, _ = _json(
        port, "POST", "/api/pipeline/run", {"mode": "journal", "journal": {"inputs": []}}
    )
    assert status == 400
    assert "Очищенный текст" in payload["error"]
    status, payload, _ = _json(
        port,
        "POST",
        "/api/pipeline/run",
        {"mode": "both", "cleanup": {"inputs": [str(tmp / "missing.pdf")]}, "journal": {}},
    )
    assert status == 400

    status, payload, _ = _json(port, "POST", "/api/kb/run", {"operation": "nope", "params": {}})
    assert status == 400
    status, payload, _ = _json(
        port,
        "POST",
        "/api/kb/run",
        {"operation": "build", "params": {"journals": [str(tmp / "missing.jsonl")], "db": str(tmp / "x.db")}},
    )
    assert status == 400
    status, payload, _ = _json(
        port,
        "POST",
        "/api/kb/run",
        {"operation": "add", "params": {"db": str(tmp / "missing.db"), "journals": [str(tmp / "j.jsonl")]}},
    )
    assert status == 400


def test_job_conflict_returns_409(server, monkeypatch):
    port = server["port"]
    app: WebApp = server["app"]
    tmp: Path = server["tmp"]
    pdf = workspace.pdfs_dir() / "doc.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4")

    def conflict(**kwargs):
        raise JobConflictError({"id": "active-1", "label": "Очистка PDF"})

    monkeypatch.setattr(app.jobs, "start", conflict)
    status, payload, _ = _json(
        port,
        "POST",
        "/api/pipeline/run",
        {
            "mode": "cleanup",
            "cleanup": {"ocr": "auto"},
        },
    )
    assert status == 409
    assert "Уже выполняется" in payload["error"]
    assert "Очистка PDF" in payload["error"]


def test_pipeline_run_uses_unified_workspace_paths(server, monkeypatch):
    port = server["port"]
    app: WebApp = server["app"]
    pdf_dir = workspace.pdfs_dir()
    pdf_dir.mkdir(parents=True, exist_ok=True)
    (pdf_dir / "doc.pdf").write_bytes(b"%PDF-1.4")
    captured = []

    def fake_start(**kwargs):
        captured.append(kwargs)
        return {
            "id": "fake-job",
            "label": kwargs["label"],
            "tab": kwargs["tab"],
            "kind": kwargs["kind"],
            "status": "queued",
            "created_at": "2026-01-01T00:00:00Z",
            "started_at": None,
            "finished_at": None,
            "duration_s": None,
            "returncode": None,
            "current_step": 0,
            "steps": [],
            "meta": kwargs.get("meta") or {},
            "error": None,
            "log_file": "",
        }

    monkeypatch.setattr(app.jobs, "start", fake_start)

    # cleanup only: fixed inputs/output/cache
    status, payload, _ = _json(port, "POST", "/api/pipeline/run", {"mode": "cleanup", "cleanup": {"ocr": "never"}})
    assert status == 202
    assert captured[-1]["kind"] == "cleanup"
    argv = captured[-1]["steps"][0]["argv"]
    assert str(workspace.pdfs_dir()) in argv
    assert argv[argv.index("-o") + 1] == str(workspace.cleaned_file())
    assert argv[argv.index("--cache-dir") + 1] == str(workspace.docling_cache_dir())

    # both: cleanup output becomes the new journal's input
    status, payload, _ = _json(
        port,
        "POST",
        "/api/pipeline/run",
        {"mode": "both", "cleanup": {"ocr": "auto"}, "journal": {"model": "m1"}},
    )
    assert status == 202
    job = captured[-1]
    assert job["kind"] == "both" and len(job["steps"]) == 2
    journal_id = job["meta"]["journal_id"]
    jdir = workspace.journal_dir(journal_id)
    journal_argv = job["steps"][1]["argv"]
    assert str(workspace.cleaned_file()) in journal_argv
    assert journal_argv[journal_argv.index("--data-dir") + 1] == str(jdir)
    assert job["steps"][0]["argv"][job["steps"][0]["argv"].index("-o") + 1] == str(workspace.cleaned_file())
    # journal step is configured with the journal settings (model)
    assert journal_argv[journal_argv.index("--model") + 1] == "m1"


def test_kb_run_build_uses_selected_journal_and_default_db(server, monkeypatch):
    port = server["port"]
    app: WebApp = server["app"]
    # create two journals in the workspace
    jdir = workspace.journals_dir() / "journal_test_1"
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "journal.jsonl").write_text(
        json.dumps({"id": "E1", "label": "факт", "summary": "s", "text": "t", "position": {"doc": "d.pdf"}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    status, dbdata, _ = _json(port, "GET", "/api/kb/databases")
    assert status == 200
    assert any(item["id"] == "journal_test_1" for item in dbdata["journals"])
    assert dbdata["default_db"] == str(workspace.default_database_path())
    assert dbdata["default_combined"] == str(workspace.default_combined_path())

    captured = []

    def fake_start(**kwargs):
        captured.append(kwargs)
        return {
            "id": "fake-kb",
            "label": kwargs["label"],
            "tab": kwargs["tab"],
            "kind": kwargs["kind"],
            "status": "queued",
            "created_at": "2026-01-01T00:00:00Z",
            "started_at": None,
            "finished_at": None,
            "duration_s": None,
            "returncode": None,
            "current_step": 0,
            "steps": [],
            "meta": kwargs.get("meta") or {},
            "error": None,
            "log_file": "",
        }

    monkeypatch.setattr(app.jobs, "start", fake_start)
    status, payload, _ = _json(
        port,
        "POST",
        "/api/kb/run",
        {"operation": "build", "params": {"journals": ["journal_test_1"], "llm_url": "http://127.0.0.1:8080"}},
    )
    assert status == 202
    step = captured[-1]["steps"][0]
    argv = step["argv"]
    assert argv[argv.index("--journal") + 1] == str(jdir / "journal.jsonl")
    assert argv[argv.index("--db") + 1] == str(workspace.default_database_path())


def test_journal_dry_run_job_end_to_end(server):
    port = server["port"]
    app: WebApp = server["app"]
    ws_root = Path(app.jobs.data_dir).parent  # not used; workspace env points to tmp
    # create a cleaned text file in the unified workspace
    cleaned = workspace.cleaned_file()
    cleaned.parent.mkdir(parents=True, exist_ok=True)
    cleaned.write_text(
        "# Линейная алгебра\n\n" + "Матрица — это таблица чисел. Умножение матриц задаётся формулой. " * 40,
        encoding="utf-8",
    )
    payload = {
        "mode": "journal",
        "journal": {
            "dry_run": True,
            "target_tokens": 120,
            "min_block_tokens": 60,
            "max_block_tokens": 240,
            "chars_per_token": 3.3,
            "window": 1,
            "log_level": "INFO",
        },
    }
    status, response, _ = _json(port, "POST", "/api/pipeline/run", payload)
    assert status == 202
    job = response["job"]
    assert job["tab"] == "journal" and job["kind"] == "journal"
    journal_id = job["meta"]["journal_id"]
    assert journal_id.startswith("journal_")
    assert job["meta"]["mode"] == "journal"
    done = app.jobs.wait(job["id"], timeout=30)
    assert done["status"] == "succeeded", app.jobs.get(job["id"])["log_tail"]
    jdir = workspace.journal_dir(journal_id)
    assert (jdir / "blocks.json").exists()
    assert not (jdir / "journal.jsonl").exists()  # dry-run writes no journal

    status, overview, _ = _json(port, "GET", "/api/journal/overview?journal=" + journal_id)
    assert status == 200
    assert overview["blocks"]["blocks"] >= 1
    assert overview["blocks"]["documents"] == 1
    assert overview["journal"]["exists"] is False
    assert overview["state"] is None

    status, ws, _ = _json(port, "GET", "/api/workspace")
    assert status == 200
    assert ws["cleaned"]["exists"] is True
    assert any(item["id"] == journal_id for item in ws["journals"])
    assert ws["journals"][0]["id"] == journal_id

    status, job_payload, _ = _json(port, "GET", f"/api/jobs/{job['id']}?tail=100")
    assert status == 200
    assert job_payload["job"]["status"] == "succeeded"
    assert "dry run" in job_payload["job"]["log_tail"].lower()

    # a second journal run creates a different folder without overwriting the first
    status, response2, _ = _json(port, "POST", "/api/pipeline/run", payload)
    assert status == 202
    journal_id2 = response2["job"]["meta"]["journal_id"]
    assert journal_id2 != journal_id
    done2 = app.jobs.wait(response2["job"]["id"], timeout=30)
    assert done2["status"] == "succeeded"
    assert (workspace.journal_dir(journal_id) / "blocks.json").exists()
    assert (workspace.journal_dir(journal_id2) / "blocks.json").exists()
