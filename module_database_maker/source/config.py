"""Run configuration and CLI parsing for module_database_maker.

The dataclass is the single source of truth for defaults (CONTRACT section
6.1); ``parse_args`` only overrides them from the command line and validates
the relationships between the sizing options.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields
from pathlib import Path

from .schema import BlockOptions

#: ``module_database_maker/`` - everything (data, logs) lives below it.
BASE_DIR: Path = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """All knobs of one run, with CONTRACT defaults."""

    input_paths: list[Path] = field(default_factory=list)  # default: data/input
    recursive: bool = False
    data_dir: Path = BASE_DIR / "data"
    blocks_file: Path | None = None  # default data_dir/"blocks.json"
    journal_file: Path | None = None  # default data_dir/"journal.jsonl"
    state_file: Path | None = None  # default data_dir/"state.json"
    log_dir: Path | None = None  # default data_dir/"logs"

    model: str = ""
    llm_url: str = "http://127.0.0.1:8080"

    target_tokens: int = 1000
    min_block_tokens: int = 600
    max_block_tokens: int = 1400
    chars_per_token: float = 3.3
    window: int = 2

    num_predict: int = 3072
    temperature: float = 0.0
    seed: int = 42
    think: bool = False
    request_timeout: float = 300.0
    retries: int = 2
    repair_attempts: int = 1

    grounding_min: float = 0.30
    verify_grounding: bool = True
    max_summary_chars: int = 200
    min_text_chars: int = 20
    empty_streak_warn: int = 5

    resume: bool = False
    force: bool = False
    rebuild_blocks: bool = False
    retry_failed: bool = False
    limit: int | None = None
    dry_run: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.input_paths = [Path(item) for item in (self.input_paths or [self.data_dir / "input"])]
        self.blocks_file = Path(self.blocks_file) if self.blocks_file is not None else self.data_dir / "blocks.json"
        self.journal_file = (
            Path(self.journal_file) if self.journal_file is not None else self.data_dir / "journal.jsonl"
        )
        self.state_file = Path(self.state_file) if self.state_file is not None else self.data_dir / "state.json"
        self.log_dir = Path(self.log_dir) if self.log_dir is not None else self.data_dir / "logs"

    def block_options(self) -> BlockOptions:
        """Sizing options handed to the splitter (CONTRACT 5.1 / 6.3)."""
        return BlockOptions(
            target_tokens=self.target_tokens,
            min_tokens=self.min_block_tokens,
            max_tokens=self.max_block_tokens,
            chars_per_token=self.chars_per_token,
        )

    def ensure_dirs(self) -> None:
        """Create data dir, log dir and the parents of every output file."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        assert self.log_dir is not None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for target in (self.blocks_file, self.journal_file, self.state_file):
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        """JSON/log friendly view: paths become strings, lists stay lists."""
        out: dict = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Path):
                out[item.name] = str(value)
            elif isinstance(value, (list, tuple)):
                out[item.name] = [str(entry) if isinstance(entry, Path) else entry for entry in value]
            else:
                out[item.name] = value
        return out


def parse_args(argv: list[str] | None = None) -> Config:
    """Parse the CLI described in CONTRACT 6.1 into a :class:`Config`."""
    parser = argparse.ArgumentParser(
        prog="module_database_maker",
        description=(
            "Turn a folder of extracted textbook text (.md/.txt) into an append-only "
            "JSONL journal of atomic knowledge records using a local llama.cpp "
            "server (OpenAI-compatible HTTP API)."
        ),
    )

    parser.add_argument("--input", dest="input_paths", type=Path, action="append", metavar="PATH",
                        help="document or folder to process; repeatable (default: data/input)")
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=Config.recursive,
                        help="walk sub-folders when --input is a folder")
    parser.add_argument("--data-dir", type=Path, default=Config.data_dir)
    parser.add_argument("--blocks-file", type=Path, default=None)
    parser.add_argument("--journal", type=Path, default=None, dest="journal_file")
    parser.add_argument("--state-file", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)

    parser.add_argument(
        "--model",
        default=Config.model,
        help="optional override of the model id reported by the server "
             "(default: use the first id from GET /v1/models)",
    )
    parser.add_argument(
        "--llm-url",
        default=Config.llm_url,
        help="base URL of the llama.cpp server (default: http://127.0.0.1:8080)",
    )

    parser.add_argument("--target-tokens", type=int, default=Config.target_tokens)
    parser.add_argument("--min-block-tokens", type=int, default=Config.min_block_tokens)
    parser.add_argument("--max-block-tokens", type=int, default=Config.max_block_tokens)
    parser.add_argument("--chars-per-token", type=float, default=Config.chars_per_token)
    parser.add_argument("--window", type=int, default=Config.window)

    parser.add_argument("--num-predict", type=int, default=Config.num_predict)
    parser.add_argument("--temperature", type=float, default=Config.temperature)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=Config.think,
                        help="ask the model to reason out loud (default: off)")
    parser.add_argument("--request-timeout", type=float, default=Config.request_timeout)
    parser.add_argument("--retries", type=int, default=Config.retries)
    parser.add_argument("--repair-attempts", type=int, default=Config.repair_attempts)
    parser.add_argument("--grounding-min", type=float, default=Config.grounding_min)
    parser.add_argument("--verify-grounding", action=argparse.BooleanOptionalAction,
                        default=Config.verify_grounding)
    parser.add_argument("--max-summary-chars", type=int, default=Config.max_summary_chars)
    parser.add_argument("--min-text-chars", type=int, default=Config.min_text_chars)
    parser.add_argument("--empty-streak-warn", type=int, default=Config.empty_streak_warn)

    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=Config.resume)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=Config.force)
    parser.add_argument("--rebuild-blocks", action=argparse.BooleanOptionalAction, default=Config.rebuild_blocks)
    parser.add_argument("--retry-failed", action=argparse.BooleanOptionalAction, default=Config.retry_failed)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=Config.dry_run)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=Config.log_level)

    args = parser.parse_args(argv)

    if args.target_tokens < 100:
        parser.error("--target-tokens must be >= 100")
    if not (args.min_block_tokens <= args.target_tokens <= args.max_block_tokens):
        parser.error("sizes must satisfy --min-block-tokens <= --target-tokens <= --max-block-tokens")
    if args.chars_per_token <= 0:
        parser.error("--chars-per-token must be > 0")
    if args.window < 1:
        parser.error("--window must be >= 1")
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    if args.repair_attempts < 0:
        parser.error("--repair-attempts must be >= 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if not (0.0 <= args.grounding_min <= 1.0):
        parser.error("--grounding-min must be in [0, 1]")
    if args.empty_streak_warn < 0:
        parser.error("--empty-streak-warn must be >= 0")

    return Config(
        input_paths=list(args.input_paths or []),
        recursive=args.recursive,
        data_dir=args.data_dir,
        blocks_file=args.blocks_file,
        journal_file=args.journal_file,
        state_file=args.state_file,
        log_dir=args.log_dir,
        model=args.model,
        llm_url=args.llm_url,
        target_tokens=args.target_tokens,
        min_block_tokens=args.min_block_tokens,
        max_block_tokens=args.max_block_tokens,
        chars_per_token=args.chars_per_token,
        window=args.window,
        num_predict=args.num_predict,
        temperature=args.temperature,
        seed=args.seed,
        think=args.think,
        request_timeout=args.request_timeout,
        retries=args.retries,
        repair_attempts=args.repair_attempts,
        grounding_min=args.grounding_min,
        verify_grounding=args.verify_grounding,
        max_summary_chars=args.max_summary_chars,
        min_text_chars=args.min_text_chars,
        empty_streak_warn=args.empty_streak_warn,
        resume=args.resume,
        force=args.force,
        rebuild_blocks=args.rebuild_blocks,
        retry_failed=args.retry_failed,
        limit=args.limit,
        dry_run=args.dry_run,
        log_level=args.log_level,
    )