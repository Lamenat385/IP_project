from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from source.web import searcher
from source.web.paths import MODULE_SEARCHER
from source.web.validation import SettingsError


def test_schema_shape_and_defaults():
    schema = searcher.schema()
    assert schema["scope"] == "searcher"
    assert schema["defaults"] == searcher.DEFAULTS
    field_keys = [f["key"] for g in schema["groups"] for f in g["fields"]]
    assert sorted(field_keys) == sorted(searcher.DEFAULTS)
    assert len(field_keys) == len(set(field_keys))
    assert schema["presets"]
    assert all("values" in preset for preset in schema["presets"])


def test_normalize_defaults_and_validation():
    values = searcher.normalize_settings({})
    assert values["batch_min"] == 15
    assert values["safesearch"] == "moderate"
    assert values["seed"] is None
    assert Path(values["themes_file"]).is_absolute()

    assert searcher.normalize_settings({"seed": "7"})["seed"] == 7
    assert searcher.normalize_settings({"dry_run": "true"})["dry_run"] is True

    bad_cases = [
        {"batch_min": 0},
        {"batch_max": 2, "batch_min": 5},
        {"batch_delay_max": 1, "batch_delay_min": 2},
        {"download_delay_max": 0.1, "download_delay_min": 1.0},
        {"safesearch": "maybe"},
        {"log_level": "NOPE"},
        {"max_search_pages": 0},
        {"search_timeout": 0},
        {"scan_min_image_coverage": 1.5},
        {"seed": "abc"},
        {"dry_run": "probably"},
        {"llm_url": "  "},
    ]
    for payload in bad_cases:
        with pytest.raises(SettingsError):
            searcher.normalize_settings(payload)


def test_build_command_flags(tmp_path):
    themes = tmp_path / "themes.txt"
    themes.write_text("математика\n", encoding="utf-8")
    settings = searcher.normalize_settings(
        {
            "themes_file": str(themes),
            "download_dir": str(tmp_path / "dl"),
            "log_dir": str(tmp_path / "logs"),
            "llm_url": "http://127.0.0.1:9999/",
            "model": "m1",
            "region": "us-en",
            "safesearch": "off",
            "batch_min": 3,
            "batch_max": 4,
            "batch_delay_min": 1.5,
            "batch_delay_max": 2.5,
            "max_batches_per_theme": 2,
            "max_results_per_theme": 12,
            "max_search_pages": 3,
            "search_timeout": 5,
            "request_timeout": 9,
            "download_retries": 1,
            "max_file_mb": 5,
            "download_delay_min": 0.5,
            "download_delay_max": 1.5,
            "relevance_retries": 4,
            "relevance_timeout": 30,
            "model_error_relevant": True,
            "scan_sample_pages": 2,
            "scan_min_text_per_page": 50,
            "scan_min_image_coverage": 0.4,
            "keep_scans": True,
            "dry_run": True,
            "log_level": "DEBUG",
            "seed": 123,
        }
    )
    step = searcher.build_command(settings, python="PY")
    argv = step["argv"]
    assert argv[:2] == ["PY", "run.py"]
    assert step["cwd"] == str(MODULE_SEARCHER)
    assert step["env"] == {}

    def pair(flag: str) -> str:
        return argv[argv.index(flag) + 1]

    assert pair("--themes-file") == str(themes)
    assert pair("--download-dir") == str(tmp_path / "dl")
    assert pair("--log-dir") == str(tmp_path / "logs")
    assert pair("--llm-url") == "http://127.0.0.1:9999"
    assert pair("--model") == "m1"
    assert pair("--region") == "us-en"
    assert pair("--safesearch") == "off"
    assert pair("--batch-min") == "3"
    assert pair("--batch-max") == "4"
    assert pair("--batch-delay-min") == "1.5"
    assert pair("--batch-delay-max") == "2.5"
    assert pair("--max-batches-per-theme") == "2"
    assert pair("--max-results-per-theme") == "12"
    assert pair("--max-search-pages") == "3"
    assert pair("--search-timeout") == "5"
    assert pair("--request-timeout") == "9"
    assert pair("--download-retries") == "1"
    assert pair("--max-file-mb") == "5"
    assert pair("--download-delay-min") == "0.5"
    assert pair("--download-delay-max") == "1.5"
    assert pair("--relevance-retries") == "4"
    assert pair("--relevance-timeout") == "30"
    assert pair("--scan-sample-pages") == "2"
    assert pair("--scan-min-text-per-page") == "50"
    assert pair("--scan-min-image-coverage") == "0.4"
    assert pair("--log-level") == "DEBUG"
    assert pair("--seed") == "123"
    for flag in ("--model-error-relevant", "--keep-scans", "--dry-run"):
        assert flag in argv
    for flag in ("--no-model-error-relevant", "--no-keep-scans", "--no-dry-run"):
        assert flag not in argv

    defaults = searcher.build_command({}, python="PY")
    default_argv = defaults["argv"]
    assert "--model" not in default_argv
    assert "--seed" not in default_argv
    assert "--no-model-error-relevant" in default_argv
    assert "--no-keep-scans" in default_argv
    assert "--no-dry-run" in default_argv


def test_themes_roundtrip(tmp_path):
    path = tmp_path / "nested" / "themes.txt"
    info = searcher.themes_info(path)
    assert info["exists"] is False and info["themes"] == []

    result = searcher.write_themes([" тема 1 ", "", "тема 2", "тема 1", "#comment"], path)
    assert result["themes"] == ["тема 1", "тема 2", "#comment"]
    assert result["count"] == 3
    assert path.read_text(encoding="utf-8") == "тема 1\nтема 2\n#comment\n"
    assert searcher.read_themes(path) == ["тема 1", "тема 2"]

    path.write_text("# comment\n\nальфа\nальфа\nбета\n", encoding="utf-8")
    assert searcher.read_themes(path) == ["альфа", "бета"]
    info = searcher.themes_info(path)
    assert info["exists"] is True and info["count"] == 2

    with pytest.raises(SettingsError):
        searcher.write_themes({"not": "a list"}, path)


def test_overview_inventory_and_runs(tmp_path):
    themes = tmp_path / "themes.txt"
    themes.write_text("альфа\nбета\n", encoding="utf-8")
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / "альфа__0001__aaa.pdf").write_bytes(b"x" * 100)
    (downloads / "альфа__0002__bbb.pdf").write_bytes(b"x" * 50)
    (downloads / "бета__0001__ccc.pdf").write_bytes(b"x" * 25)
    (downloads / "notes.txt").write_text("ignore", encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    events1 = logs / "events_20260101_000000.jsonl"
    events1.write_text(
        "\n".join(
            json.dumps(item, ensure_ascii=False)
            for item in [
                {"ts": "2026-01-01T10:00:00Z", "event": "run_start"},
                {"ts": "2026-01-01T10:01:00Z", "event": "theme_start", "theme": "альфа"},
                {
                    "ts": "2026-01-01T10:02:00Z",
                    "event": "run_end",
                    "finished": "2026-01-01T10:02:00Z",
                    "themes": 2,
                    "search_pages": 3,
                    "results_seen": 20,
                    "pdf_candidates": 5,
                    "relevant": 3,
                    "downloaded": 2,
                    "download_failed": 0,
                    "download_skipped": 1,
                    "scans_found": 1,
                    "scans_deleted": 1,
                    "kept": 1,
                    "errors": 0,
                    "per_theme": {"альфа": 4, "бета": 1},
                },
            ]
        ),
        encoding="utf-8",
    )
    (logs / "events_20260102_000000.jsonl").write_text(
        "\n".join(
            json.dumps(item, ensure_ascii=False)
            for item in [
                {"ts": "2026-01-02T10:00:00Z", "event": "run_start"},
                {
                    "ts": "2026-01-02T10:00:05Z",
                    "event": "run_aborted",
                    "reason": "model_unavailable",
                    "error": "server down",
                },
            ]
        ),
        encoding="utf-8",
    )
    log1 = logs / "run_20260101_000000.log"
    log1.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

    data = searcher.overview(
        themes_file=str(themes), download_dir=str(downloads), log_dir=str(logs)
    )
    assert data["themes"]["count"] == 2
    assert data["downloads"]["count"] == 3
    assert data["downloads"]["total_size"] == 175
    by_theme = {item["theme"]: item for item in data["downloads"]["by_theme"]}
    assert by_theme["альфа"]["files"] == 2
    assert by_theme["бета"]["files"] == 1
    assert len(data["downloads"]["recent"]) == 3

    runs = {run["run_id"]: run for run in data["runs"]}
    assert set(runs) == {"20260101_000000", "20260102_000000"}
    assert runs["20260101_000000"]["status"] == "завершён"
    assert runs["20260101_000000"]["summary"]["downloaded"] == 2
    assert runs["20260101_000000"]["summary"]["per_theme"]["альфа"] == 4
    assert runs["20260101_000000"]["event_counts"]["theme_start"] == 1
    assert runs["20260101_000000"]["log_exists"] is True
    assert runs["20260102_000000"]["status"] == "прерван"
    assert runs["20260102_000000"]["abort_reason"] == "model_unavailable"

    details = searcher.run_details(str(logs), "20260101_000000", tail=2)
    assert details["log_tail"] == "line 2\nline 3"
    assert details["events"]["summary"]["downloaded"] == 2

    with pytest.raises(SettingsError):
        searcher.run_details(str(logs), "../escape")
    with pytest.raises(FileNotFoundError):
        searcher.run_details(str(logs), "missing_run")


def test_probe_llm_online_and_offline():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        result = searcher.probe_llm(url, timeout=2)
        assert result["online"] is True
        assert result["model"] == "model-a"
        assert result["models"] == ["model-a", "model-b"]
        assert result["error"] == ""
        assert result["latency_ms"] is not None
    finally:
        server.shutdown()
        server.server_close()

    offline = searcher.probe_llm("http://127.0.0.1:1", timeout=0.3)
    assert offline["online"] is False
    assert offline["error"]
    assert offline["models"] == []
