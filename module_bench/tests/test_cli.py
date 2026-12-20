from __future__ import annotations

import json
from pathlib import Path

from argparse import Namespace

from source.bench.cli import _embeddings_api_key_from_args, _judge_api_key_from_args, _resolve_rag_mode, main
from source.bench.runner import write_jsonl
from source.bench.schema import filter_tasks, load_tasks


def _subset_dataset(path: Path, ids: list[str]) -> list:
    tasks = filter_tasks(load_tasks(Path(__file__).resolve().parents[1] / "data" / "tasks.jsonl"), ids=ids)
    write_jsonl(path, [task.to_dict() for task in tasks])
    return tasks


def test_judge_api_key_resolution(monkeypatch) -> None:
    monkeypatch.setenv("TEST_POLZA_KEY", "env-secret")
    args = Namespace(judge_api_key="", judge_api_key_env="TEST_POLZA_KEY")
    assert _judge_api_key_from_args(args) == "env-secret"
    assert _judge_api_key_from_args(Namespace(judge_api_key="direct", judge_api_key_env="")) == "direct"
    assert _judge_api_key_from_args(Namespace(judge_api_key="", judge_api_key_env="")) == ""
    try:
        _judge_api_key_from_args(Namespace(judge_api_key="", judge_api_key_env="MISSING_ENV_KEY"))
    except ValueError as exc:
        assert "MISSING_ENV_KEY" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка о незаданной переменной окружения")


def test_rag_mode_and_embeddings_key_resolution(monkeypatch) -> None:
    def args(**kw):
        base = dict(
            rag_mode="auto",
            embeddings_url="",
            embedding_model="",
            embeddings_api_key="",
            embeddings_api_key_env="",
        )
        base.update(kw)
        return Namespace(**base)

    assert _resolve_rag_mode(args()) == "bm25"
    assert _resolve_rag_mode(args(embeddings_url="https://polza.ai/api/v1", embedding_model="m")) == "embeddings"
    assert _resolve_rag_mode(args(rag_mode="hybrid", embeddings_url="https://polza.ai/api/v1", embedding_model="m")) == "hybrid"
    assert _resolve_rag_mode(args(rag_mode="bm25", embeddings_url="u", embedding_model="m")) == "bm25"
    for bad in (
        args(embeddings_url="https://polza.ai/api/v1"),
        args(embedding_model="m"),
        args(rag_mode="embeddings"),
        args(rag_mode="hybrid", embeddings_url="u"),
    ):
        try:
            _resolve_rag_mode(bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"ожидалась ошибка для {bad!r}")

    monkeypatch.setenv("TEST_EMB_KEY", "env-emb-secret")
    assert _embeddings_api_key_from_args(args(embeddings_api_key_env="TEST_EMB_KEY")) == "env-emb-secret"
    assert _embeddings_api_key_from_args(args(embeddings_api_key="direct")) == "direct"
    assert _embeddings_api_key_from_args(args()) == ""
    try:
        _embeddings_api_key_from_args(args(embeddings_api_key_env="MISSING_EMB_KEY"))
    except ValueError as exc:
        assert "MISSING_EMB_KEY" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ожидалась ошибка о незаданной переменной окружения")


def test_cli_validate_and_stats(dataset_path: Path, capsys) -> None:
    assert main(["validate", "--tasks", str(dataset_path)]) == 0
    out = capsys.readouterr().out
    assert "ok: 75" in out
    assert '"total": 75' in out

    assert main(["stats", "--tasks", str(dataset_path), "--json"]) == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["total"] == 75
    assert parsed["types"]["calculation"] == 37

    assert main(["validate", "--tasks", str(dataset_path.parent / "missing.jsonl")]) == 2


def test_cli_pipeline_dry_run(tmp_path: Path, sample_cleaned: Path, sample_db: Path, capsys) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    _subset_dataset(tasks_path, ["B001", "B062", "B071"])
    out_dir = tmp_path / "run"

    code = main(
        [
            "pipeline",
            "--dry-run",
            "--tasks",
            str(tasks_path),
            "--limit",
            "2",
            "--cleaned",
            str(sample_cleaned),
            "--db",
            str(sample_db),
            "--out-dir",
            str(out_dir),
            "--workers",
            "2",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    for name in ("clean", "rag", "db"):
        assert (out_dir / f"answers_{name}.jsonl").exists()
        assert (out_dir / f"judgments_{name}.jsonl").exists()
        answers = (out_dir / f"answers_{name}.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(answers) == 2
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["dataset"]["total"] == 2
    assert set(report["configs"]) == {"clean", "rag", "db"}
    assert report["configs"]["rag"]["summary"]["total"] == 2
    assert report["configs"]["rag"]["summary"]["dry_run"] is True
    meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["dry_run"] is True
    assert meta["tasks_total"] == 2
    assert meta["params"]["workers"] == 2
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "dry-run" in md.lower()


def test_cli_run_judge_report_steps(tmp_path: Path, sample_cleaned: Path, sample_db: Path, capsys) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    _subset_dataset(tasks_path, ["B001", "B062"])
    run_dir = tmp_path / "run"

    assert (
        main(
            [
                "run",
                "--dry-run",
                "--tasks",
                str(tasks_path),
                "--configs",
                "clean",
                "rag",
                "--cleaned",
                str(sample_cleaned),
                "--db",
                str(sample_db),
                "--out-dir",
                str(run_dir),
                "--limit",
                "1",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (run_dir / "answers_clean.jsonl").exists()
    assert (run_dir / "answers_rag.jsonl").exists()
    assert not (run_dir / "answers_db.jsonl").exists()

    assert main(["judge", "--dry-run", "--tasks", str(tasks_path), "--run-dir", str(run_dir)]) == 0
    capsys.readouterr()
    assert (run_dir / "judgments_clean.jsonl").exists()
    assert (run_dir / "judgments_rag.jsonl").exists()

    assert main(["report", "--tasks", str(tasks_path), "--run-dir", str(run_dir)]) == 0
    capsys.readouterr()
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert set(report["configs"]) == {"clean", "rag"}
    assert report["configs"]["clean"]["summary"]["correct_rate"] == 1.0
    assert "Отчёт бенчмарка" in (run_dir / "report.md").read_text(encoding="utf-8")
