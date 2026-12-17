"""Tests for the read-only review CLI (CONTRACT 6.10).

The journal and the blocks file are written by hand in ``tmp_path``; ``review``
must never call the model server, never write anything and print a stable
sample for a fixed seed.
"""

from __future__ import annotations

import json
from pathlib import Path

import review

BLOCKS: list[dict] = [
    {
        "id": "B000001",
        "order": 1,
        "doc": "algebra_7.md",
        "heading_path": ["Глава 1", "Делимость"],
        "char_start": 0,
        "char_end": 180,
        "line_start": 1,
        "line_end": 4,
        "tokens_est": 55,
        "text": (
            "# Глава 1. Делимость\n\n"
            "Число делится на 3 тогда и только тогда, когда сумма его цифр "
            "делится на 3. Этот признак позволяет быстро проверять большие "
            "числа без деления в столбик."
        ),
    },
    {
        "id": "B000002",
        "order": 2,
        "doc": "algebra_7.md",
        "heading_path": ["Глава 1", "Делимость"],
        "char_start": 180,
        "char_end": 400,
        "line_start": 5,
        "line_end": 8,
        "tokens_est": 60,
        "text": (
            "Признак делимости на 9: число делится на 9, если сумма его цифр "
            "делится на 9. Аналогично формулируется признак делимости на 4 "
            "по двум последним цифрам числа."
        ),
    },
    {
        "id": "B000003",
        "order": 3,
        "doc": "geometry_8.md",
        "heading_path": ["Глава 2", "Треугольники"],
        "char_start": 0,
        "char_end": 170,
        "line_start": 1,
        "line_end": 4,
        "tokens_est": 50,
        "text": (
            "# Глава 2. Треугольники\n\n"
            "Сумма углов треугольника равна 180 градусам. В равнобедренном "
            "треугольнике углы при основании равны, а медиана к основанию "
            "является биссектрисой и высотой."
        ),
    },
    {
        "id": "B000004",
        "order": 4,
        "doc": "physics_9.md",
        "heading_path": ["Глава 3", "Плотность"],
        "char_start": 0,
        "char_end": 190,
        "line_start": 1,
        "line_end": 4,
        "tokens_est": 58,
        "text": (
            "# Глава 3. Плотность\n\n"
            "Плотность вещества равна отношению массы тела к его объёму. "
            "Плотность воды при 4 градусах Цельсия равна 1000 кг/м3. "
            "Формула плотности записывается как rho = m / V."
        ),
    },
]

#: ``(id, label, summary, text, block_id)`` - five records over four blocks.
RECORDS: list[tuple[str, str, str, str, str]] = [
    (
        "E000001",
        "факт",
        "Плотность воды при 4 градусах",
        "Плотность воды при 4 градусах Цельсия равна 1000 кг/м3.",
        "B000004",
    ),
    (
        "E000002",
        "факт",
        "Сумма углов треугольника",
        "Сумма углов треугольника равна 180 градусам.",
        "B000003",
    ),
    (
        "E000003",
        "закон",
        "Признак делимости на три",
        "Число делится на 3 тогда и только тогда, когда сумма его цифр делится на 3.",
        "B000001",
    ),
    (
        "E000004",
        "закон",
        "Признак делимости на девять",
        "Число делится на 9, если сумма его цифр делится на 9.",
        "B000002",
    ),
    (
        "E000005",
        "умение",
        "Проверять делимость без деления в столбик",
        "Применять признак делимости на 3 для быстрой проверки больших чисел.",
        "B000001",
    ),
]


def write_blocks(path: Path) -> Path:
    payload = {
        "version": 1,
        "created_at": "2026-12-01T12:00:00+00:00",
        "input_sha256": "0" * 64,
        "documents": [
            {"name": "algebra_7.md", "path": "input/algebra_7.md", "sha256": "a" * 64,
             "chars": 400, "blocks": 2},
            {"name": "geometry_8.md", "path": "input/geometry_8.md", "sha256": "b" * 64,
             "chars": 170, "blocks": 1},
            {"name": "physics_9.md", "path": "input/physics_9.md", "sha256": "c" * 64,
             "chars": 190, "blocks": 1},
        ],
        "options": {
            "target_tokens": 100,
            "min_tokens": 50,
            "max_tokens": 200,
            "chars_per_token": 3.3,
        },
        "blocks": BLOCKS,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def write_journal(
    path: Path,
    records: list[tuple[str, str, str, str, str]] | None = None,
) -> Path:
    """Write ``(id, label, summary, text, block_id)`` lines; defaults to RECORDS."""
    positions = {
        block["id"]: {
            "doc": block["doc"],
            "heading_path": block["heading_path"],
            "char_start": block["char_start"],
            "char_end": block["char_end"],
            "line_start": block["line_start"],
            "line_end": block["line_end"],
        }
        for block in BLOCKS
    }
    lines = []
    for record_id, label, summary, text, block_id in records or RECORDS:
        payload = {
            "id": record_id,
            "label": label,
            "summary": summary,
            "text": text,
            "block_id": block_id,
            "position": positions[block_id],
            "run_id": "20261201_120000",
            "prompt_version": "1",
            "created_at": "2026-12-01T12:04:11+00:00",
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def snapshot(root: Path) -> dict[str, tuple[int, bytes]]:
    """mtime + bytes of every file below ``root``."""

    return {
        str(path.relative_to(root)): (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_stats_prints_label_counts_and_lengths(tmp_path: Path, capsys):
    journal = write_journal(tmp_path / "journal.jsonl")
    blocks = write_blocks(tmp_path / "blocks.json")

    code = review.main(
        ["--journal", str(journal), "--blocks", str(blocks), "--stats"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert f"journal: {journal} (5 record(s))" in out
    assert "records: 5" in out
    assert "факт: 2" in out
    assert "закон: 2" in out
    assert "умение: 1" in out
    assert "text length: min=" in out
    assert "summary length: min=" in out
    assert "records per document:" in out
    assert "algebra_7.md: 3" in out
    assert "geometry_8.md: 1" in out
    assert "physics_9.md: 1" in out


def test_per_label_sampling_is_stable_and_writes_nothing(tmp_path: Path, capsys):
    journal = write_journal(tmp_path / "journal.jsonl")
    blocks = write_blocks(tmp_path / "blocks.json")
    before = snapshot(tmp_path)

    args = ["--journal", str(journal), "--blocks", str(blocks), "--per-label", "2",
            "--seed", "42"]

    assert review.main(args) == 0
    first = capsys.readouterr().out
    assert review.main(args) == 0
    second = capsys.readouterr().out

    assert first == second
    assert "=== факт: 2 record(s), showing 2 ===" in first
    assert "=== закон: 2 record(s), showing 2 ===" in first
    assert "=== умение: 1 record(s), showing 1 ===" in first
    assert "[E000001]" in first
    assert "block:    B000004" in first
    assert "block text (" in first
    assert "<block not found in blocks.json>" not in first

    assert snapshot(tmp_path) == before


def test_per_label_limit_caps_the_sample(tmp_path: Path, capsys):
    journal = write_journal(tmp_path / "journal.jsonl")
    blocks = write_blocks(tmp_path / "blocks.json")
    before = snapshot(tmp_path)

    code = review.main(
        ["--journal", str(journal), "--blocks", str(blocks), "--per-label", "1",
         "--seed", "42"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "=== факт: 2 record(s), showing 1 ===" in out
    assert "=== умение: 1 record(s), showing 1 ===" in out
    assert snapshot(tmp_path) == before


def test_legacy_label_is_folded_into_the_other_bucket(tmp_path: Path, capsys):
    """A pre-v5 journal must not look valid: sampling folds into `прочее`.

    ``--stats`` already folded every unknown label into ``прочее``; sampling now
    uses the same bucket instead of printing a section per unknown label.
    """
    legacy = [
        ("E000001", "численный факт", "Плотность воды при 4 градусах",
         "Плотность воды при 4 градусах Цельсия равна 1000 кг/м3.", "B000004"),
    ]
    journal = write_journal(tmp_path / "journal.jsonl", legacy)
    blocks = write_blocks(tmp_path / "blocks.json")

    code = review.main(["--journal", str(journal), "--blocks", str(blocks), "--stats"])
    stats = capsys.readouterr().out
    assert code == 0
    assert "прочее: 1" in stats
    assert "численный факт" not in stats

    code = review.main(
        ["--journal", str(journal), "--blocks", str(blocks), "--per-label", "5",
         "--seed", "42"]
    )
    sample = capsys.readouterr().out
    assert code == 0
    assert "=== прочее: 1 record(s), showing 1 ===" in sample
    assert "=== численный факт" not in sample
    # The record itself still shows its stored label, so the legacy value stays
    # visible to the reviewer instead of being silently renamed.
    assert "label:    численный факт" in sample


def test_missing_journal_prints_a_clear_message(tmp_path: Path, capsys):
    blocks = write_blocks(tmp_path / "blocks.json")
    missing = tmp_path / "journal.jsonl"
    assert not missing.exists()

    code = review.main(["--journal", str(missing), "--blocks", str(blocks), "--stats"])

    out = capsys.readouterr().out
    assert code == 1
    assert f"journal not found: {missing}" in out
    assert "run `python run.py` first" in out
    assert "--journal" in out


def test_empty_journal_reports_nothing_to_sample(tmp_path: Path, capsys):
    journal = tmp_path / "journal.jsonl"
    journal.write_text("", encoding="utf-8")
    blocks = write_blocks(tmp_path / "blocks.json")
    before = snapshot(tmp_path)

    code = review.main(["--journal", str(journal), "--blocks", str(blocks)])

    out = capsys.readouterr().out
    assert code == 1
    assert "journal is empty: nothing to sample" in out
    assert snapshot(tmp_path) == before


def test_stats_on_empty_journal_returns_one_like_sampling(tmp_path: Path, capsys):
    journal = tmp_path / "journal.jsonl"
    journal.write_text("", encoding="utf-8")
    blocks = write_blocks(tmp_path / "blocks.json")
    before = snapshot(tmp_path)

    stats_code = review.main(["--journal", str(journal), "--blocks", str(blocks), "--stats"])
    stats_out = capsys.readouterr().out
    sample_code = review.main(["--journal", str(journal), "--blocks", str(blocks)])
    sample_out = capsys.readouterr().out

    assert stats_code == sample_code == 1
    assert "journal is empty" in stats_out
    assert "journal is empty" in sample_out
    assert "--journal" in stats_out
    assert "--journal" in sample_out
    assert "records: 0" not in stats_out
    assert snapshot(tmp_path) == before


def test_missing_journal_returns_one_for_stats_and_samples(tmp_path: Path, capsys):
    blocks = write_blocks(tmp_path / "blocks.json")
    missing = tmp_path / "nope.jsonl"

    stats_code = review.main(["--journal", str(missing), "--blocks", str(blocks), "--stats"])
    stats_out = capsys.readouterr().out
    sample_code = review.main(["--journal", str(missing), "--blocks", str(blocks)])
    sample_out = capsys.readouterr().out

    assert stats_code == sample_code == 1
    assert "journal not found" in stats_out
    assert "journal not found" in sample_out
    assert "--journal" in stats_out
    assert "--journal" in sample_out


def test_samples_are_numbered_with_a_one_based_ordinal(tmp_path: Path, capsys):
    journal = write_journal(tmp_path / "journal.jsonl")
    blocks = write_blocks(tmp_path / "blocks.json")

    code = review.main(
        ["--journal", str(journal), "--blocks", str(blocks), "--per-label", "2", "--seed", "42"]
    )
    out = capsys.readouterr().out

    assert code == 0
    # The "закон" records sit at journal indices 3 and 4; the printed
    # ordinals restart at 1 for each label instead of repeating the indices.
    assert "1. [E000003]" in out
    assert "2. [E000004]" in out
    assert "3. [E000003]" not in out
    assert "4. [E000004]" not in out


# --------------------------------------------------------------------------- #
# run.py startup errors (same CLI batch; test_run_cli.py is owned elsewhere)
# --------------------------------------------------------------------------- #


def test_run_returns_two_when_the_data_dir_is_unusable(tmp_path: Path, capsys):
    import run as run_module

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "book.md").write_text("# Книга\n\nАбзац текста книги.\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.write_text("not a directory", encoding="utf-8")

    code = run_module.main(["--input", str(input_dir), "--data-dir", str(data_dir)])

    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert str(data_dir) in captured.err
    assert "Traceback" not in captured.err


def test_run_startup_error_prints_a_traceback_only_in_debug(tmp_path: Path, capsys):
    import run as run_module

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.write_text("not a directory", encoding="utf-8")

    code = run_module.main(
        ["--input", str(input_dir), "--data-dir", str(data_dir), "--log-level", "DEBUG"]
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert "Traceback" in captured.err