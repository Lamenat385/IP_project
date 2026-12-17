"""Manual sampling of the journal for TASK 53 (CONTRACT 6.10).

``review.py`` reads ``journal.jsonl`` and ``blocks.json`` and prints a handful
of records per label together with the text of the block they came from.  It
never calls the model server and never writes anything: it is a read-only review tool.

Examples (from ``module_database_maker/``)::

    python review.py --per-label 2
    python review.py --stats
    python review.py --journal data/journal.jsonl --blocks data/blocks.json --seed 7
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from source.blocks import load_blocks
from source.config import BASE_DIR
from source.journal import Journal
from source.schema import LABELS, Block, Record

DEFAULT_JOURNAL = BASE_DIR / "data" / "journal.jsonl"
DEFAULT_BLOCKS = BASE_DIR / "data" / "blocks.json"

#: Bucket shared by ``--stats`` and sampling for any label outside ``LABELS``
#: (a legacy journal, a hand-edited file; defensive, should be empty).
OTHER_LABEL = "прочее"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the review CLI described in CONTRACT 6.10."""
    parser = argparse.ArgumentParser(
        prog="review.py",
        description=(
            "Print a random sample of journal records per label together with "
            "the central block text they were extracted from. Read-only: no "
            "model server calls, no file writes."
        ),
    )
    parser.add_argument(
        "--journal",
        type=Path,
        default=DEFAULT_JOURNAL,
        help="journal.jsonl to read (default: data/journal.jsonl)",
    )
    parser.add_argument(
        "--blocks",
        type=Path,
        default=DEFAULT_BLOCKS,
        help="blocks.json used to look up block text (default: data/blocks.json)",
    )
    parser.add_argument(
        "--per-label",
        type=int,
        default=5,
        metavar="N",
        help="how many random records to print per label (default: 5)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print label counts and text/summary length statistics instead of samples",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for reproducible samples (default: 42)",
    )
    args = parser.parse_args(argv)
    if args.per_label < 0:
        parser.error("--per-label must be >= 0")
    return args


def _safe_stdout() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover - non-text streams
        pass


def load_records(path: Path) -> list[Record]:
    """Read the journal through :class:`~.journal.Journal` (malformed lines skipped)."""
    journal = Journal(path)
    journal.load()
    return journal.records


def load_block_map(path: Path) -> dict[str, Block]:
    """Return ``block_id -> Block``; an unreadable blocks file yields ``{}``."""
    if not path.exists():
        print(f"warning: blocks file not found: {path}", file=sys.stderr)
        return {}
    try:
        blocks, _meta = load_blocks(path)
    except ValueError as exc:
        print(f"warning: cannot read blocks file: {exc}", file=sys.stderr)
        return {}
    return {block.id: block for block in blocks}


def _format_median(values: list[int | float]) -> str:
    median = statistics.median(values)
    if float(median).is_integer():
        return str(int(median))
    return f"{median:.1f}"


def _heading_text(record: Record) -> str:
    heading = " > ".join(record.position.heading_path)
    return heading or "-"


def print_record(position: int, record: Record, block: Block | None) -> None:
    """Print one record with its position and the central block text."""
    print(f"{position}. [{record.id}] {record.summary}")
    print(f"   label:    {record.label}")
    print(f"   block:    {record.block_id}")
    print(
        "   position: {doc} | chars {start}:{end} | lines {line_start}-{line_end} | {heading}".format(
            doc=record.position.doc,
            start=record.position.char_start,
            end=record.position.char_end,
            line_start=record.position.line_start,
            line_end=record.position.line_end,
            heading=_heading_text(record),
        )
    )
    print(
        f"   run:      {record.run_id or '-'} | prompt_version "
        f"{record.prompt_version or '-'} | created {record.created_at or '-'}"
    )
    print("   text:")
    for line in (record.text.strip() or "-").splitlines():
        print(f"     {line}")

    if block is None:
        print("   block text: <block not found in blocks.json>")
        return

    print(f"   block text ({block.char_start}:{block.char_end}):")
    for line in (block.text.strip() or "-").splitlines():
        print(f"     {line}")


def sample_records(
    records: list[Record],
    blocks: dict[str, Block],
    per_label: int,
    seed: int,
) -> None:
    """Print ``per_label`` random records for each label (journal order).

    Any label outside ``LABELS`` — a legacy ``численный факт`` record, a
    hand-edited journal — is folded into the same :data:`OTHER_LABEL` bucket
    that ``--stats`` reports, so an outdated journal cannot look valid.
    """
    groups: dict[str, list[tuple[int, Record]]] = {label: [] for label in LABELS}
    groups[OTHER_LABEL] = []
    for index, record in enumerate(records):
        label = record.label if record.label in LABELS else OTHER_LABEL
        groups[label].append((index, record))

    rng = random.Random(seed)
    printed_any = False
    for label in list(LABELS) + [OTHER_LABEL]:
        group = groups.get(label) or []
        if not group:
            continue
        chosen = rng.sample(group, k=min(per_label, len(group)))
        chosen.sort(key=lambda item: item[0])

        print(f"=== {label}: {len(group)} record(s), showing {len(chosen)} ===")
        for number, (_index, record) in enumerate(chosen, start=1):
            print_record(number, record, blocks.get(record.block_id))
            print()
        printed_any = True

    if not printed_any:
        print("journal contains no records")


def print_stats(records: list[Record]) -> None:
    """Print label counts, length statistics and records per document."""
    print(f"records: {len(records)}")

    counts = Counter(record.label for record in records)
    print("per label:")
    for label in LABELS:
        print(f"  {label}: {counts.get(label, 0)}")
    other = sum(count for label, count in counts.items() if label not in LABELS)
    if other:
        print(f"  {OTHER_LABEL}: {other}")

    for name, field_name in (("text", "text"), ("summary", "summary")):
        lengths = [len(getattr(record, field_name) or "") for record in records]
        if not lengths:
            continue
        print(
            f"{name} length: min={min(lengths)} median={_format_median(lengths)} "
            f"max={max(lengths)}"
        )

    print("records per document:")
    per_document = Counter(record.position.doc for record in records)
    if not per_document:
        print("  (none)")
    for document, count in sorted(per_document.items()):
        print(f"  {document}: {count}")


def main(argv: list[str] | None = None) -> int:
    """Run the review CLI; ``0`` on success, ``1`` when there is nothing to show."""
    args = parse_args(argv)
    _safe_stdout()

    if not args.journal.exists():
        print(f"journal not found: {args.journal}")
        print("run `python run.py` first, or pass --journal PATH")
        return 1

    records = load_records(args.journal)
    blocks = load_block_map(args.blocks)

    print(f"journal: {args.journal} ({len(records)} record(s))")
    print(f"blocks:  {args.blocks} ({len(blocks)} block(s))")
    print()

    # Both --stats and sampling treat a missing/empty journal the same way:
    # exit code 1 with an actionable message.
    if not records:
        print(f"journal is empty: nothing to sample ({args.journal})")
        print("run `python run.py` first, or pass --journal PATH")
        return 1

    if args.stats:
        print_stats(records)
        return 0

    sample_records(records, blocks, args.per_label, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())