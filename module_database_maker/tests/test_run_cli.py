"""Integration tests for the ``run.py`` CLI (CONTRACT 6.9).

The real :class:`source.pipeline.Pipeline` is exercised end to end; only the
model client is replaced, by monkeypatching ``Extractor`` in
``source.pipeline``.  Nothing here touches the network, the llama.cpp server or
``data/``.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

import pytest

import run as run_module
import source.pipeline as pipeline_module
from source.config import parse_args
from source.model import ModelError, ModelReply, ModelUnavailable
from source.schema import ModelRecord

#: Same tiny fixture as the pipeline suite: one paragraph per document.
DOCUMENTS: dict[str, str] = {
    "algebra_7.md": (
        "# Глава 1. Делимость\n\n"
        "Число делится на 3 тогда и только тогда, когда сумма его цифр "
        "делится на 3. Признак делимости на 9 формулируется так: число "
        "делится на 9, если сумма его цифр делится на 9.\n"
    ),
    "geometry_8.md": (
        "# Глава 2. Треугольники\n\n"
        "Сумма углов треугольника равна 180 градусам. В равнобедренном "
        "треугольнике углы при основании равны, а медиана, проведённая к "
        "основанию, является биссектрисой и высотой.\n"
    ),
    "physics_9.md": (
        "# Глава 3. Плотность\n\n"
        "Плотность вещества равна отношению массы тела к его объёму. "
        "Плотность воды при 4 градусах Цельсия равна 1000 кг/м3. Формула "
        "плотности записывается как rho = m / V.\n"
    ),
}


class CliExtractor:
    """Minimal offline replacement for :class:`source.model.Extractor`."""

    def __init__(self, on_extract=None) -> None:
        self.calls = 0
        self.ensure_calls = 0
        self._on_extract = on_extract

    def ensure_model(self) -> None:
        self.ensure_calls += 1

    def _central_text(self, window, central_id: str) -> str:
        for block in window:
            if block.id == central_id:
                return block.text.strip()
        raise AssertionError(f"central block {central_id} not in the window")

    def extract(self, window, central_id: str) -> ModelReply:
        self.calls += 1
        if self._on_extract is not None:
            self._on_extract(self)
        text = self._central_text(window, central_id)
        record = ModelRecord(
            label="факт",
            summary=f"Знание номер {central_id}",
            text=text,
            block_id=central_id,
        )
        return ModelReply(records=[record], raw="fake extract")

    def repair(self, window, central_id, invalid, issues) -> ModelReply:
        self.calls += 1
        return ModelReply(records=[], raw="fake repair")


def make_input(tmp_path: Path, documents: dict[str, str] | None = None) -> Path:
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (documents or DOCUMENTS).items():
        (input_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return input_dir


def cli_args(input_dir: Path, tmp_path: Path) -> list[str]:
    return ["--input", str(input_dir), "--data-dir", str(tmp_path / "data")]


def install_extractor(monkeypatch, extractor: CliExtractor) -> CliExtractor:
    monkeypatch.setattr(
        pipeline_module, "Extractor", lambda cfg, logger, events: extractor
    )
    return extractor


@pytest.fixture(autouse=True)
def restore_dbmaker_logger():
    """Undo the global logging changes made by ``setup_logging``."""

    logger = logging.getLogger("dbmaker")
    handlers = list(logger.handlers)
    level = logger.level
    propagate = logger.propagate

    yield

    for handler in logger.handlers:
        if handler not in handlers:
            handler.close()
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


# --------------------------------------------------------------------------- #
# exit codes
# --------------------------------------------------------------------------- #


def test_main_returns_zero_on_success_and_prints_log_paths(
    tmp_path: Path, monkeypatch, capsys
):
    input_dir = make_input(tmp_path)
    extractor = install_extractor(monkeypatch, CliExtractor())

    code = run_module.main(cli_args(input_dir, tmp_path))

    assert code == 0
    assert extractor.ensure_calls == 1
    assert extractor.calls == 3

    out = capsys.readouterr().out
    assert "log file:" in out
    assert "event log:" in out

    data_dir = tmp_path / "data"
    journal = data_dir / "journal.jsonl"
    assert journal.exists()
    assert len(journal.read_text(encoding="utf-8").splitlines()) == 3
    assert (data_dir / "journal.json").exists()
    assert (data_dir / "state.json").exists()

    log_files = list((data_dir / "logs").glob("run_*.log"))
    event_files = list((data_dir / "logs").glob("events_*.jsonl"))
    assert len(log_files) == 1
    assert len(event_files) == 1
    assert str(log_files[0].resolve()) in out
    assert str(event_files[0].resolve()) in out

    # The event stream records the run and the accepted records.
    events = [
        line
        for line in event_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any('"event": "run_start"' in line for line in events)
    assert any('"event": "run_end"' in line for line in events)


def test_model_unavailable_returns_two(tmp_path: Path, monkeypatch, capsys):
    input_dir = make_input(tmp_path)
    extractor = install_extractor(monkeypatch, CliExtractor())

    def unavailable() -> None:
        raise ModelUnavailable("cannot reach llama.cpp server at http://127.0.0.1:8080")

    monkeypatch.setattr(extractor, "ensure_model", unavailable)

    code = run_module.main(cli_args(input_dir, tmp_path))

    assert code == 2
    assert not (tmp_path / "data" / "journal.jsonl").exists()
    captured = capsys.readouterr()
    assert "log file:" in captured.out


def test_missing_documents_return_two(tmp_path: Path, monkeypatch, capsys):
    empty_input = tmp_path / "empty_input"
    empty_input.mkdir()
    install_extractor(monkeypatch, CliExtractor())

    code = run_module.main(cli_args(empty_input, tmp_path))

    assert code == 2
    assert not (tmp_path / "data" / "journal.jsonl").exists()
    captured = capsys.readouterr()
    assert "log file:" in captured.out
    assert "event log:" in captured.out


def test_keyboard_interrupt_returns_130(tmp_path: Path, monkeypatch, capsys):
    input_dir = make_input(tmp_path)
    extractor = install_extractor(monkeypatch, CliExtractor())

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(extractor, "ensure_model", interrupted)

    code = run_module.main(cli_args(input_dir, tmp_path))

    assert code == 130
    captured = capsys.readouterr()
    assert "log file:" in captured.out


def test_summary_with_errors_returns_one(tmp_path: Path, monkeypatch, capsys):
    input_dir = make_input(tmp_path)

    def fail(extractor: CliExtractor) -> None:
        raise ModelError("extract failed after 3 attempt(s)")

    extractor = install_extractor(monkeypatch, CliExtractor(on_extract=fail))

    code = run_module.main(cli_args(input_dir, tmp_path))

    assert code == 1
    assert extractor.calls == 3
    assert not (tmp_path / "data" / "journal.jsonl").exists()
    state = (tmp_path / "data" / "state.json").read_text(encoding="utf-8")
    assert '"failed_blocks"' in state
    assert "B000001" in state
    captured = capsys.readouterr()
    assert "log file:" in captured.out


def test_retry_failed_alone_continues_and_returns_zero(
    tmp_path: Path, monkeypatch, capsys
):
    input_dir = make_input(tmp_path)

    def fail(extractor: CliExtractor) -> None:
        raise ModelError("extract failed after 3 attempt(s)")

    install_extractor(monkeypatch, CliExtractor(on_extract=fail))
    assert run_module.main(cli_args(input_dir, tmp_path)) == 1

    # --retry-failed alone (no --resume) must continue the existing run.
    install_extractor(monkeypatch, CliExtractor())
    code = run_module.main(cli_args(input_dir, tmp_path) + ["--retry-failed"])

    assert code == 0
    journal = tmp_path / "data" / "journal.jsonl"
    assert len(journal.read_text(encoding="utf-8").splitlines()) == 3
    state = (tmp_path / "data" / "state.json").read_text(encoding="utf-8")
    assert '"failed_blocks": []' in state
    captured = capsys.readouterr()
    assert "log file:" in captured.out


# --------------------------------------------------------------------------- #
# CLI configuration for the llama.cpp server
# --------------------------------------------------------------------------- #


def test_parse_args_llama_cpp_defaults_and_overrides():
    cfg = parse_args([])
    assert cfg.model == ""
    assert cfg.llm_url == "http://127.0.0.1:8080"
    assert cfg.num_predict == 3072
    assert cfg.think is False
    assert not hasattr(cfg, "num_ctx")

    custom = parse_args(
        [
            "--llm-url",
            "http://127.0.0.1:9999/",
            "--model",
            "model.gguf",
            "--think",
        ]
    )
    assert custom.llm_url == "http://127.0.0.1:9999/"
    assert custom.model == "model.gguf"
    assert custom.think is True

    with pytest.raises(SystemExit):
        parse_args(["--num-ctx", "4096"])


# --------------------------------------------------------------------------- #
# import safety
# --------------------------------------------------------------------------- #


def test_importing_run_does_not_execute_main(tmp_path: Path, monkeypatch, capsys):
    assert callable(run_module.main)
    assert run_module.__name__ != "__main__"

    never = tmp_path / "never"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--input", str(tmp_path / "nope"), "--data-dir", str(never)],
    )

    module = importlib.reload(run_module)

    assert callable(module.main)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert not never.exists()