"""CLI entry point of module_database_maker (CONTRACT 6.9).

Usage (from ``module_database_maker/``)::

    python run.py --dry-run --input data/input
    python run.py --limit 3
    python run.py --resume

Exit codes: ``0`` - success, ``1`` - at least one block failed after the
model retries, ``2`` - the model/input is unusable, the data or log directories
cannot be created, or a run had to be refused (unfinished journal without
``--resume``/``--force``), ``130`` - interrupted with Ctrl+C.
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime
from pathlib import Path

from source.config import parse_args
from source.logging_setup import setup_logging
from source.model import ModelUnavailable
from source.pipeline import Pipeline


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the pipeline and translate the outcome to a code."""
    cfg = parse_args(argv)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = cfg.log_dir
    assert log_dir is not None
    try:
        cfg.ensure_dirs()
        logger, events = setup_logging(log_dir, run_id, cfg.log_level)
    except OSError as exc:
        # Unusable data/log directories (a data dir that is a file, missing
        # permissions, ...) are a startup problem, not a crash.
        print(f"error: cannot prepare output directories: {exc}", file=sys.stderr)
        print(f"       data dir: {cfg.data_dir}", file=sys.stderr)
        print(f"       log dir:  {log_dir}", file=sys.stderr)
        if str(getattr(cfg, "log_level", "")).upper() == "DEBUG":
            traceback.print_exc()
        return 2

    log_file = (log_dir / f"run_{run_id}.log").resolve()
    events_file = (log_dir / f"events_{run_id}.jsonl").resolve()
    logger.info("log file: %s", log_file)
    logger.info("event log: %s", events_file)

    pipeline = Pipeline(cfg, logger, events, run_id)
    try:
        summary = pipeline.run()
    except ModelUnavailable as exc:
        logger.error("cannot start: %s", exc)
        events.emit("run_aborted", reason="model_unavailable", error=str(exc))
        _print_log_paths(log_file, events_file)
        return 2
    except FileNotFoundError as exc:
        logger.error("cannot start: %s", exc)
        events.emit("run_aborted", reason="file_not_found", error=str(exc))
        _print_log_paths(log_file, events_file)
        return 2
    except SystemExit as exc:
        message = str(exc) or "run refused"
        logger.error("%s", message)
        events.emit("run_aborted", reason="system_exit", error=message)
        _print_log_paths(log_file, events_file)
        return 2
    except KeyboardInterrupt:
        logger.warning("interrupted by user")
        events.emit("run_aborted", reason="keyboard_interrupt")
        _print_log_paths(log_file, events_file)
        return 130
    except Exception as exc:  # noqa: BLE001 - report, do not dump a traceback
        logger.exception("unexpected failure: %r", exc)
        events.emit("run_aborted", reason="unexpected_error", error=repr(exc))
        _print_log_paths(log_file, events_file)
        return 1

    logger.info("summary: %s", summary.as_dict())
    _print_log_paths(log_file, events_file)
    return 0 if summary.errors == 0 else 1


def _print_log_paths(log_file: Path, events_file: Path) -> None:
    """Make the log locations visible even when log levels hide INFO."""
    print(f"log file: {log_file}")
    print(f"event log: {events_file}")


if __name__ == "__main__":
    sys.exit(main())