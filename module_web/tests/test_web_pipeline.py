from __future__ import annotations

import json
from pathlib import Path

import pytest

from source.web import pipeline
from source.web.paths import MODULE_DB_MAKER, MODULE_PDF2MD
from source.web.validation import SettingsError


def test_schemas_cover_all_defaults():
    for schema_fn, defaults in (
        (pipeline.cleanup_schema, pipeline.CLEANUP_DEFAULTS),
        (pipeline.journal_schema, pipeline.JOURNAL_DEFAULTS),
    ):
        schema = schema_fn()
        keys = [f["key"] for g in schema["groups"] for f in g["fields"]]
        assert sorted(keys) == sorted(defaults)
        assert len(keys) == len(set(keys))
        assert schema["presets"]


def test_cleanup_normalize_and_validation(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    values = pipeline.normalize_cleanup_settings(
        {"inputs": [str(pdf)], "format": "txt", "output": None, "pages": "1 - 5"}, check_paths=True
    )
    assert values["inputs"] == [str(pdf.resolve())]
    assert values["format"] == "txt"
    assert values["output"].endswith("cleaned.txt")
    assert values["pages"] == "1-5"
    assert Path(values["cache_dir"]).is_absolute()
    assert values["clean"] is True
    assert values["dehyphenate"] is True

    single = pipeline.normalize_cleanup_settings({"inputs": [str(pdf)], "pages": " 7 "})
    assert single["pages"] == "7"
    assert pipeline.normalize_cleanup_settings(
        {"inputs": [str(pdf)], "cache_dir": ""}
    )["cache_dir"] == ""

    for payload in (
        {"inputs": []},
        {"inputs": ["   "]},
        {"inputs": [str(pdf)], "format": "pdf"},
        {"inputs": [str(pdf)], "ocr": "sometimes"},
        {"inputs": [str(pdf)], "ocr_engine": "magic"},
        {"inputs": [str(pdf)], "device": "tpu"},
        {"inputs": [str(pdf)], "verbosity": "loud"},
        {"inputs": [str(pdf)], "pages": "abc"},
        {"inputs": [str(pdf)], "pages": "0-3"},
        {"inputs": [str(pdf)], "pages": "5-2"},
    ):
        with pytest.raises(SettingsError):
            pipeline.normalize_cleanup_settings(payload)
    with pytest.raises(SettingsError):
        pipeline.normalize_cleanup_settings({"inputs": [str(tmp_path / "missing.pdf")]}, check_paths=True)


def test_build_cleanup_command_all_flags(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    out = tmp_path / "out.md"
    cache = tmp_path / "cache"
    settings = {
        "inputs": [str(pdf)],
        "output": str(out),
        "format": "md",
        "recursive": True,
        "split": True,
        "title": "Сборник",
        "ocr": "always",
        "ocr_engine": "easyocr",
        "ocr_lang": "ru, en",
        "tables": False,
        "device": "cpu",
        "formulas": False,
        "pages": "2-4",
        "cache_dir": str(cache),
        "clean": True,
        "keep_headers_footers": True,
        "keep_repeated_lines": True,
        "drop_toc": True,
        "dehyphenate": False,
        "keep_page_numbers": True,
        "keep_noise": True,
        "keep_references": True,
        "collapse_whitespace": False,
        "fix_symbols": False,
        "sanitize_formulas": False,
        "verbosity": "verbose",
    }
    step = pipeline.build_cleanup_command(settings, python="PY")
    argv = step["argv"]
    assert argv[:3] == ["PY", "-m", "docconvert"]
    assert step["cwd"] == str(MODULE_PDF2MD)
    assert step["env"]["PYTHONPATH"] == str(MODULE_PDF2MD / "source")
    assert str(pdf) in argv
    def pair(flag: str) -> str:
        return argv[argv.index(flag) + 1]
    assert pair("-o") == str(out)
    assert pair("--format") == "md"
    assert pair("--title") == "Сборник"
    assert pair("--ocr") == "always"
    assert pair("--ocr-engine") == "easyocr"
    assert pair("--device") == "cpu"
    assert pair("--pages") == "2-4"
    assert pair("--cache-dir") == str(cache)
    assert argv.count("--ocr-lang") == 2
    langs = [argv[i + 1] for i, item in enumerate(argv) if item == "--ocr-lang"]
    assert langs == ["ru", "en"]
    for flag in (
        "--recursive",
        "--split",
        "--no-tables",
        "--no-formulas",
        "--keep-headers-footers",
        "--keep-repeated-lines",
        "--drop-toc",
        "--no-dehyphenate",
        "--keep-page-numbers",
        "--keep-noise",
        "--keep-references",
        "--no-collapse",
        "--no-fix-symbols",
        "--no-sanitize-formulas",
        "-v",
    ):
        assert flag in argv

    # --no-clean disables all cleanup sub-flags
    no_clean = pipeline.build_cleanup_command(
        {"inputs": [str(pdf)], "clean": False, "keep_noise": True, "dehyphenate": False},
        check_paths=False,
        python="PY",
    )
    clean_argv = no_clean["argv"]
    assert "--no-clean" in clean_argv
    assert "--keep-noise" not in clean_argv
    assert "--no-dehyphenate" not in clean_argv
    assert "-q" not in clean_argv
    quiet = pipeline.build_cleanup_command(
        {"inputs": [str(pdf)], "verbosity": "quiet"}, check_paths=False, python="PY"
    )
    assert "-q" in quiet["argv"]

    with pytest.raises(SettingsError):
        pipeline.build_cleanup_command(
            {"inputs": [str(tmp_path / "missing.pdf")]}, check_paths=True, python="PY"
        )


def test_journal_normalize_and_validation(tmp_path):
    md = tmp_path / "doc.md"
    md.write_text("text", encoding="utf-8")
    values = pipeline.normalize_journal_settings(
        {"inputs": [str(md)], "data_dir": str(tmp_path / "data")}, check_paths=True
    )
    assert values["inputs"] == [str(md.resolve())]
    assert values["data_dir"] == str((tmp_path / "data").resolve())
    assert values["limit"] is None
    assert values["grounding_min"] == pytest.approx(0.3)
    assert values["journal_file"] == ""
    assert values["verify_grounding"] is True

    for payload in (
        {"inputs": []},
        {"inputs": [str(md)], "target_tokens": 500, "min_block_tokens": 600, "max_block_tokens": 1400},
        {"inputs": [str(md)], "target_tokens": 1000, "min_block_tokens": 600, "max_block_tokens": 900},
        {"inputs": [str(md)], "target_tokens": 50},
        {"inputs": [str(md)], "chars_per_token": 0},
        {"inputs": [str(md)], "window": 0},
        {"inputs": [str(md)], "retries": -1},
        {"inputs": [str(md)], "repair_attempts": -1},
        {"inputs": [str(md)], "grounding_min": 1.1},
        {"inputs": [str(md)], "max_summary_chars": 0},
        {"inputs": [str(md)], "limit": 0},
        {"inputs": [str(md)], "log_level": "TRACE"},
        {"inputs": [str(md)], "temperature": 3},
    ):
        with pytest.raises(SettingsError):
            pipeline.normalize_journal_settings(payload)
    with pytest.raises(SettingsError):
        pipeline.normalize_journal_settings(
            {"inputs": [str(tmp_path / "missing.md")]}, check_paths=True
        )
    assert pipeline.normalize_journal_settings(
        {"inputs": [str(md)], "limit": "3", "resume": "1", "force": "0"}
    )["limit"] == 3


def test_build_journal_command(tmp_path):
    md = tmp_path / "doc.md"
    md.write_text("text", encoding="utf-8")
    out = tmp_path / "journal.jsonl"
    data_dir = tmp_path / "data"
    settings = {
        "inputs": [str(md)],
        "data_dir": str(data_dir),
        "recursive": True,
        "blocks_file": str(data_dir / "blocks_custom.json"),
        "journal_file": str(out),
        "state_file": str(data_dir / "state_custom.json"),
        "log_dir": str(data_dir / "logs_custom"),
        "llm_url": "http://127.0.0.1:9999/",
        "model": "m",
        "target_tokens": 800,
        "min_block_tokens": 400,
        "max_block_tokens": 1200,
        "chars_per_token": 3.5,
        "window": 3,
        "num_predict": 4096,
        "temperature": 0.2,
        "seed": 7,
        "think": True,
        "request_timeout": 120,
        "retries": 1,
        "repair_attempts": 2,
        "grounding_min": 0.25,
        "verify_grounding": False,
        "max_summary_chars": 150,
        "min_text_chars": 30,
        "empty_streak_warn": 3,
        "resume": True,
        "retry_failed": True,
        "rebuild_blocks": True,
        "limit": 5,
        "dry_run": True,
        "log_level": "DEBUG",
    }
    step = pipeline.build_journal_command(settings, python="PY")
    argv = step["argv"]
    assert argv[:2] == ["PY", "run.py"]
    assert step["cwd"] == str(MODULE_DB_MAKER)
    assert step["env"] == {}
    def pair(flag: str) -> str:
        return argv[argv.index(flag) + 1]
    assert argv.count("--input") == 1
    assert pair("--input") == str(md.resolve())
    assert "--recursive" in argv
    assert pair("--data-dir") == str(data_dir.resolve())
    assert pair("--blocks-file") == str((data_dir / "blocks_custom.json").resolve())
    assert pair("--journal") == str(out.resolve())
    assert pair("--state-file") == str((data_dir / "state_custom.json").resolve())
    assert pair("--log-dir") == str((data_dir / "logs_custom").resolve())
    assert pair("--llm-url") == "http://127.0.0.1:9999"
    assert pair("--model") == "m"
    assert pair("--target-tokens") == "800"
    assert pair("--min-block-tokens") == "400"
    assert pair("--max-block-tokens") == "1200"
    assert pair("--chars-per-token") == "3.5"
    assert pair("--window") == "3"
    assert pair("--num-predict") == "4096"
    assert pair("--temperature") == "0.2"
    assert pair("--seed") == "7"
    assert "--think" in argv
    assert pair("--request-timeout") == "120"
    assert pair("--retries") == "1"
    assert pair("--repair-attempts") == "2"
    assert pair("--grounding-min") == "0.25"
    assert "--no-verify-grounding" in argv
    assert pair("--max-summary-chars") == "150"
    assert pair("--min-text-chars") == "30"
    assert pair("--empty-streak-warn") == "3"
    assert "--resume" in argv and "--retry-failed" in argv and "--rebuild-blocks" in argv
    assert pair("--limit") == "5"
    assert "--dry-run" in argv
    assert pair("--log-level") == "DEBUG"

    # override inputs (for the two-step pipeline): no original input in argv
    other = tmp_path / "cleaned.md"
    other.write_text("cleaned", encoding="utf-8")
    chained = pipeline.build_journal_command(
        {"inputs": [str(md)], "data_dir": str(data_dir)},
        override_inputs=[str(other)],
        python="PY",
    )
    chained_argv = chained["argv"]
    assert chained_argv.count("--input") == 1
    assert other.resolve().as_posix() in Path(
        chained_argv[chained_argv.index("--input") + 1]
    ).as_posix()
    assert "--no-verify-grounding" not in chained_argv
    assert "--verify-grounding" in chained_argv
    assert "--resume" not in chained_argv and "--force" not in chained_argv

    with pytest.raises(SettingsError):
        pipeline.build_journal_command(
            {"inputs": [str(md)]},
            override_inputs=[str(tmp_path / "not_created_yet.md")],
            check_paths=True,
            python="PY",
        )


def test_journal_overview_and_warnings(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    journal = data_dir / "journal.jsonl"
    records = [
        {
            "id": "E000001",
            "label": "факт",
            "summary": "Сводка 1",
            "text": "Текст про матрицы",
            "block_id": "B1",
            "position": {"doc": "a.pdf"},
            "created_at": "2026-01-01T00:00:00Z",
        },
        {
            "id": "E000002",
            "label": "закон",
            "summary": "Сводка 2",
            "text": "Другой текст",
            "block_id": "B2",
            "position": {"doc": "b.pdf"},
            "created_at": "2026-01-02T00:00:00Z",
        },
        {
            "id": "E000003",
            "label": "факт",
            "summary": "Сводка 1 дубль",
            "text": "Текст про матрицы!",
            "block_id": "B2",
            "position": {"doc": "b.pdf"},
            "created_at": "2026-01-03T00:00:00Z",
        },
    ]
    journal.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n{bad json\n",
        encoding="utf-8",
    )
    (data_dir / "state.json").write_text(
        json.dumps(
            {
                "run_id": "r1",
                "model": "m",
                "prompt_version": "6",
                "processed": 2,
                "records": 3,
                "last_block_id": "B2",
                "next_index": 3,
                "failed_blocks": ["B9"],
                "finished": False,
                "started_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-02T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "blocks.json").write_text(
        json.dumps(
            {
                "version": 1,
                "created_at": "2026-01-01T00:00:00Z",
                "input_sha256": "abc",
                "documents": [{"name": "a.pdf"}, {"name": "b.pdf"}],
                "blocks": [{"id": "B1"}, {"id": "B2"}],
            }
        ),
        encoding="utf-8",
    )

    overview = pipeline.journal_overview(data_dir=str(data_dir))
    j = overview["journal"]
    assert j["records"] == 3
    assert j["malformed"] == 1
    assert j["unique"] == 2 and j["duplicates"] == 1
    assert j["labels"] == {"факт": 2, "закон": 1, "умение": 0}
    assert j["docs"] == 2
    assert j["blocks_used"] == 2
    assert j["created_min"] == "2026-01-01T00:00:00Z"
    assert j["created_max"] == "2026-01-03T00:00:00Z"
    assert {item["doc"]: item["records"] for item in j["by_doc"]} == {"a.pdf": 1, "b.pdf": 2}
    assert len(j["recent"]) == 3
    assert overview["state"]["failed_blocks"] == 1
    assert overview["state"]["finished"] is False
    assert overview["blocks"]["documents"] == 2
    assert overview["blocks"]["blocks"] == 2
    assert "warnings" not in overview

    empty = pipeline.journal_overview(data_dir=str(tmp_path / "empty_data"))
    assert empty["journal"]["exists"] is False
    assert empty["journal"]["records"] == 0
    assert empty["state"] is None and empty["blocks"] is None


def test_workspace_overview_and_journals(tmp_path):
    from source.web import workspace

    root = tmp_path / "ws"
    (workspace.pdfs_dir(root)).mkdir(parents=True)
    (workspace.pdfs_dir(root) / "a.pdf").write_bytes(b"%PDF-1.4 " + b"x" * 100)
    (workspace.pdfs_dir(root) / "b.pdf").write_bytes(b"%PDF-1.4")
    workspace.ensure(root)
    cleaned = workspace.cleaned_file(root)
    cleaned.write_text("hello", encoding="utf-8")

    # create two journals; the second must not overwrite the first
    first_id = workspace.new_journal_id(root)
    def make_journal(journal_id, text):
        jdir = workspace.journal_dir(journal_id, root)
        jdir.mkdir(parents=True)
        (jdir / "journal.jsonl").write_text(
            json.dumps(
                {
                    "id": "E000001",
                    "label": "факт",
                    "summary": text,
                    "text": text,
                    "position": {"doc": "a.pdf"},
                },
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )
        (jdir / "state.json").write_text(json.dumps({"finished": True, "processed": 1}), encoding="utf-8")
        (jdir / "blocks.json").write_text(json.dumps({"documents": [{"name": "a.pdf"}], "blocks": [{"id": "B1"}]}), encoding="utf-8")

    make_journal(first_id, "one")
    second_id = workspace.new_journal_id(root)
    assert first_id != second_id
    make_journal(second_id, "two")

    overview = workspace.workspace_overview(root)
    assert overview["pdfs"]["count"] == 2
    assert overview["pdfs"]["total_size"] == 117
    assert overview["cleaned"]["exists"] is True
    assert overview["cleaned"]["chars"] == 5
    assert len(overview["journals"]) == 2
    assert {item["id"] for item in overview["journals"]} == {first_id, second_id}
    latest = overview["latest_journal"]
    assert latest["records"] == 1
    assert latest["state"]["finished"] is True
    assert latest["blocks"]["blocks"] == 1

    scan = workspace.journal_overview_by_id(first_id, root)
    assert scan["journal"]["records"] == 1
    assert scan["journal"]["recent"][0]["summary"] == "one"
    assert scan["state"]["finished"] is True
    try:
        workspace.journal_dir("../escape", root)
        raise AssertionError("path traversal accepted")
    except ValueError:
        pass
    try:
        workspace.journal_overview_by_id("missing", root)
        raise AssertionError("missing journal accepted")
    except FileNotFoundError:
        pass
