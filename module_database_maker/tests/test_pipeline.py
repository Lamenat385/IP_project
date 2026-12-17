"""Integration tests for the sequential extraction pipeline (CONTRACT 5.2/5.3, 6.8).

Every test runs fully offline: a :class:`RecordingExtractor` stands in for the
llama.cpp client, all paths point inside ``tmp_path`` and the source documents
are tiny synthetic ``.md`` files (ASCII + Cyrillic) written by the fixture.

Three one-block documents give exactly three blocks, which keeps the journal
ids, the ``state.json`` indices and the resume behaviour easy to assert.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from source.blocks import build_blocks, load_blocks, save_blocks
from source.config import Config
from source.journal import StateStore
from source.model import ModelError, ModelReply
from source.pipeline import Pipeline
from source.prompts import PROMPT_VERSION, build_repair_prompt, build_user_prompt
from source.schema import Block, ModelRecord

#: Logger used by the pipeline in these tests.  It is deliberately *not* called
#: ``dbmaker`` so pytest's ``caplog`` keeps working even after another suite
#: reconfigured that logger (``logging_setup`` sets ``propagate = False``).
LOGGER_NAME = "pipeline.integration"

#: One short paragraph per document -> one block per document.
DOCUMENTS: dict[str, list[str]] = {
    "algebra_7.md": [
        "# Глава 1. Делимость",
        "Число делится на 3 тогда и только тогда, когда сумма его цифр "
        "делится на 3. Признак делимости на 9 формулируется так: число "
        "делится на 9, если сумма его цифр делится на 9.",
    ],
    "geometry_8.md": [
        "# Глава 2. Треугольники",
        "Сумма углов треугольника равна 180 градусам. В равнобедренном "
        "треугольнике углы при основании равны, а медиана, проведённая к "
        "основанию, является биссектрисой и высотой.",
    ],
    "physics_9.md": [
        "# Глава 3. Плотность",
        "Плотность вещества равна отношению массы тела к его объёму. "
        "Плотность воды при 4 градусах Цельсия равна 1000 кг/м3. Формула "
        "плотности записывается как rho = m / V.",
    ],
}

#: Two blocks in one document (the second window contains the first block), so a
#: record copied from the first block into the second one is *grounded* and can
#: only be caught by the duplicate rule.
DUPLICATE_DOCUMENTS: dict[str, list[str]] = {
    "algebra_7.md": [
        "# Глава 1. Делимость",
        "Число делится на 3 тогда и только тогда, когда сумма его цифр "
        "делится на 3. Этот признак позволяет быстро проверять большие числа "
        "без деления в столбик, что особенно удобно при работе с "
        "многозначными числами.",
        "Признак делимости на 9: число делится на 9, если сумма его цифр "
        "делится на 9. Аналогично формулируется признак делимости на 3, "
        "только сумма цифр должна делиться на 3, а не на 9.",
        "Признак делимости на 4: число делится на 4, если две его последние "
        "цифры образуют число, которое делится на 4. Например, число 1312 "
        "делится на 4, потому что 12 делится на 4.",
    ],
    "geometry_8.md": [
        "# Глава 2. Треугольники",
        "Сумма углов треугольника равна 180 градусам. В равнобедренном "
        "треугольнике углы при основании равны, а медиана, проведённая к "
        "основанию, является биссектрисой и высотой.",
    ],
}


# --------------------------------------------------------------------------- #
# helpers / fixture
# --------------------------------------------------------------------------- #


def write_documents(base: Path, documents: dict[str, list[str]]) -> Path:
    """Write ``name -> paragraphs`` as UTF-8 ``.md`` files under ``base``."""

    base.mkdir(parents=True, exist_ok=True)
    for name, paragraphs in documents.items():
        (base / name).write_text(
            "\n\n".join(paragraphs) + "\n", encoding="utf-8", newline="\n"
        )
    return base


def make_config(
    tmp_path: Path,
    documents: dict[str, list[str]] | None = None,
    **overrides: object,
) -> Config:
    """Config with every path inside ``tmp_path`` and small blocks."""

    input_dir = write_documents(tmp_path / "input", documents or DOCUMENTS)
    options: dict[str, object] = {
        "input_paths": [input_dir],
        "data_dir": tmp_path / "data",
        "log_dir": tmp_path / "data" / "logs",
        "target_tokens": 100,
        "min_block_tokens": 50,
        "max_block_tokens": 200,
        "repair_attempts": 1,
        "empty_streak_warn": 5,
    }
    options.update(overrides)
    return Config(**options)


def central_block(window: list[Block], central_id: str) -> Block:
    for block in window:
        if block.id == central_id:
            return block
    raise AssertionError(f"central block {central_id} is not in the window")


class RecordingExtractor:
    """Offline stand-in for :class:`source.model.Extractor`.

    ``handler(kind, central_id, window, invalid) -> list[ModelRecord]`` decides
    the answer; it may raise :class:`~source.model.ModelError` to emulate a dead
    model.  Every request is recorded (with the exact prompt) in ``requests``.
    """

    def __init__(self, handler=None) -> None:
        self._seen = 0
        self.calls = 0
        self.repairs = 0
        self.ensure_calls = 0
        self.requests: list[dict[str, object]] = []
        self.handler = handler or self._default

    def _default(self, kind, central_id, window, invalid):  # noqa: ANN001
        block = central_block(window, central_id)
        self._seen += 1
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {self._seen}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    def ensure_model(self) -> None:
        self.ensure_calls += 1

    def extract(self, window, central_id):
        return self._call("extract", window, central_id, None, ())

    def repair(self, window, central_id, invalid, issues):
        return self._call("repair", window, central_id, invalid, issues)

    def _call(self, kind, window, central_id, invalid, issues):
        self.calls += 1
        if kind == "extract":
            prompt = build_user_prompt(window, central_id)
        else:
            self.repairs += 1
            prompt = build_repair_prompt(window, central_id, invalid, issues)
        self.requests.append(
            {
                "kind": kind,
                "central_id": central_id,
                "window_ids": [block.id for block in window],
                "prompt": prompt,
            }
        )
        records = self.handler(kind, central_id, list(window), invalid)
        return ModelReply(records=list(records), raw=f"fake {kind}")


def run_pipeline(
    cfg: Config, extractor: RecordingExtractor, run_id: str = "20261201_120000"
):
    """Run a fresh :class:`Pipeline` with ``extractor`` injected."""

    pipeline = Pipeline(cfg, logging.getLogger(LOGGER_NAME), None, run_id)
    pipeline.extractor = extractor
    return pipeline, pipeline.run()


def read_journal(cfg: Config) -> list[dict]:
    path = cfg.journal_file
    assert path is not None
    if not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_state(cfg: Config) -> dict:
    path = cfg.state_file
    assert path is not None
    state = StateStore.load(Path(path))
    assert state is not None
    return state


def blocks_content_digest(cfg: Config) -> str:
    """Independent recomputation of the canonical ``blocks_sha256`` recipe.

    Only the block content, the input hash and the block options enter the
    digest: ``created_at`` and absolute document paths in ``blocks.json`` are
    volatile and must not invalidate a resume.
    """

    path = cfg.blocks_file
    assert path is not None
    blocks, meta = load_blocks(Path(path))
    payload = {
        "input_sha256": str(meta.get("input_sha256") or ""),
        "options": meta.get("options") or {},
        "blocks": [
            {
                "id": block.id,
                "doc": block.doc,
                "heading_path": list(block.heading_path),
                "char_start": block.char_start,
                "char_end": block.char_end,
                "text": block.text,
            }
            for block in blocks
        ],
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return make_config(tmp_path)


# --------------------------------------------------------------------------- #
# 1. happy path
# --------------------------------------------------------------------------- #


def test_happy_path_writes_journal_snapshot_and_state(cfg: Config):
    extractor = RecordingExtractor()
    _, summary = run_pipeline(cfg, extractor)

    assert summary.blocks_total == 3
    assert summary.processed_blocks == 3
    assert summary.records_accepted == 3
    assert summary.records_rejected == 0
    assert summary.records_repaired == 0
    assert summary.duplicates == 0
    assert summary.empty_blocks == 0
    assert summary.errors == 0
    assert summary.model_calls == 3
    assert summary.labels == {"факт": 3}
    assert summary.finished  # ISO timestamp, not empty

    records = read_journal(cfg)
    assert [record["id"] for record in records] == ["E000001", "E000002", "E000003"]
    assert [record["block_id"] for record in records] == [
        "B000001",
        "B000002",
        "B000003",
    ]
    assert all(record["label"] == "факт" for record in records)
    assert all(record["run_id"] == "20261201_120000" for record in records)
    assert all(record["prompt_version"] == PROMPT_VERSION for record in records)
    assert all(record["position"]["doc"] for record in records)
    assert all(record["created_at"] for record in records)

    snapshot_path = cfg.data_dir / "journal.json"
    assert snapshot_path.exists()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot == records

    state = read_state(cfg)
    assert state["next_index"] == 3
    assert state["processed"] == 3
    assert state["records"] == 3
    assert state["finished"] is True
    assert state["failed_blocks"] == []
    assert state["model"] == cfg.model
    assert state["last_block_id"] == "B000003"
    assert state["prompt_version"] == PROMPT_VERSION

    blocks_path = cfg.blocks_file
    assert blocks_path is not None
    assert state["blocks_sha256"] == blocks_content_digest(cfg)
    # The digest follows the block content, not the volatile file bytes
    # (created_at, absolute paths), otherwise a rebuild always "differs".
    assert state["blocks_sha256"] != hashlib.sha256(
        Path(blocks_path).read_bytes()
    ).hexdigest()


# --------------------------------------------------------------------------- #
# 2. duplicate across blocks
# --------------------------------------------------------------------------- #


def test_duplicate_across_blocks_is_rejected(tmp_path: Path, caplog):
    cfg = make_config(tmp_path, DUPLICATE_DOCUMENTS)
    shared: dict[str, str] = {}

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        block = central_block(window, central_id)
        if central_id in ("B000001", "B000002"):
            if central_id == "B000001":
                shared["summary"] = "Признак делимости на три"
                shared["text"] = block.text.strip()
            # B000002 repeats the summary and the text of the accepted record of
            # B000001, but reports it for another central block.
            return [
                ModelRecord(
                    label="факт",
                    summary=shared["summary"],
                    text=shared["text"],
                    block_id=central_id,
                )
            ]
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    extractor = RecordingExtractor(handler)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(cfg, extractor)

    records = read_journal(cfg)
    assert summary.duplicates == 1
    assert summary.records_rejected == 1
    assert summary.records_accepted == 2
    assert len(records) == 2
    assert [record["block_id"] for record in records] == ["B000001", "B000003"]
    assert "E_DUPLICATE" in caplog.text
    assert "codes=E_DUPLICATE" in caplog.text

    state = read_state(cfg)
    assert state["records"] == 2
    assert state["next_index"] == 3


# --------------------------------------------------------------------------- #
# 3./4. repair path
# --------------------------------------------------------------------------- #


def test_repair_turns_invalid_reply_into_accepted_record(tmp_path: Path):
    cfg = make_config(tmp_path)
    broken_text: dict[str, str] = {}

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        block = central_block(window, central_id)
        if kind == "extract" and central_id == "B000002":
            broken_text["text"] = block.text.strip()
            return [
                ModelRecord(
                    label="факт",
                    summary="",  # E_SUMMARY_EMPTY
                    text=block.text.strip(),
                    block_id=central_id,
                )
            ]
        if kind == "repair":
            return [
                ModelRecord(
                    label="факт",
                    summary="Исправленное знание",
                    text=block.text.strip(),
                    block_id=central_id,
                )
            ]
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    extractor = RecordingExtractor(handler)
    _, summary = run_pipeline(cfg, extractor)

    assert summary.records_repaired == 1
    assert summary.records_accepted == 3
    assert summary.records_rejected == 0
    assert summary.model_calls == 4  # three extracts + one repair
    assert [request["kind"] for request in extractor.requests] == [
        "extract",
        "extract",
        "repair",
        "extract",
    ]

    records = read_journal(cfg)
    assert [record["id"] for record in records] == ["E000001", "E000002", "E000003"]
    repaired = records[1]
    assert repaired["block_id"] == "B000002"
    assert repaired["summary"] == "Исправленное знание"
    assert repaired["text"] == broken_text["text"]


def test_repair_exhaustion_rejects_the_record(tmp_path: Path):
    cfg = make_config(tmp_path)

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        block = central_block(window, central_id)
        if central_id == "B000002":
            # Both the first answer and the repair keep the empty summary.
            return [
                ModelRecord(
                    label="факт",
                    summary="",
                    text=block.text.strip(),
                    block_id=central_id,
                )
            ]
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    extractor = RecordingExtractor(handler)
    _, summary = run_pipeline(cfg, extractor)

    assert summary.records_rejected == 1
    assert summary.records_repaired == 0
    assert summary.records_accepted == 2
    assert summary.model_calls == 4  # three extracts + one repair attempt
    assert summary.errors == 0

    records = read_journal(cfg)
    assert len(records) == 2
    assert [record["block_id"] for record in records] == ["B000001", "B000003"]
    assert all(record["summary"] for record in records)

    state = read_state(cfg)
    assert state["next_index"] == 3
    assert state["records"] == 2


# --------------------------------------------------------------------------- #
# 4b. repair policy: only fixable codes reach the model
# --------------------------------------------------------------------------- #


def test_duplicate_record_is_rejected_without_a_repair_call(tmp_path: Path, caplog):
    cfg = make_config(tmp_path, DUPLICATE_DOCUMENTS)
    shared: dict[str, str] = {}

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        block = central_block(window, central_id)
        if central_id == "B000001":
            shared["summary"] = "Признак делимости на три"
            shared["text"] = block.text.strip()
        if central_id in ("B000001", "B000002"):
            # B000002 reports exactly the record already accepted for B000001.
            return [
                ModelRecord(
                    label="факт",
                    summary=shared["summary"],
                    text=shared["text"],
                    block_id=central_id,
                )
            ]
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    extractor = RecordingExtractor(handler)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(cfg, extractor)

    # A duplicate can never be repaired, so the model is not asked to try.
    assert extractor.repairs == 0
    assert [request["kind"] for request in extractor.requests] == [
        "extract",
        "extract",
        "extract",
    ]
    assert summary.duplicates == 1
    assert summary.records_rejected == 1
    assert summary.records_accepted == 2
    # Rejected with the duplicate code. E_NOT_GROUNDED may also fire because the
    # repeated text belongs to the neighbouring block, not to the central one -
    # that is the new central-block grounding rule working as intended.
    assert "E_DUPLICATE" in caplog.text
    assert [record["block_id"] for record in read_journal(cfg)] == [
        "B000001",
        "B000003",
    ]


def test_label_error_is_repaired(tmp_path: Path):
    cfg = make_config(tmp_path)

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        block = central_block(window, central_id)
        if kind == "extract" and central_id == "B000002":
            return [
                ModelRecord(
                    label="неизвестная метка",  # E_LABEL -> repairable
                    summary="Знание с меткой, которую надо исправить",
                    text=block.text.strip(),
                    block_id=central_id,
                )
            ]
        if kind == "repair":
            return [
                ModelRecord(
                    label="факт",
                    summary="Исправленная метка",
                    text=block.text.strip(),
                    block_id=central_id,
                )
            ]
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    extractor = RecordingExtractor(handler)
    _, summary = run_pipeline(cfg, extractor)

    assert extractor.repairs == 1
    assert summary.records_repaired == 1
    assert summary.records_rejected == 0
    assert summary.records_accepted == 3
    assert summary.model_calls == 4  # three extracts + one repair
    assert [record["id"] for record in read_journal(cfg)] == [
        "E000001",
        "E000002",
        "E000003",
    ]


# --------------------------------------------------------------------------- #
# 5. empty replies and the empty-streak warning
# --------------------------------------------------------------------------- #


def test_empty_replies_count_and_warn_after_the_streak(tmp_path: Path, caplog):
    cfg = make_config(tmp_path, empty_streak_warn=2)
    extractor = RecordingExtractor(lambda kind, central_id, window, invalid: [])

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(cfg, extractor)

    assert summary.empty_blocks == 3
    assert summary.records_accepted == 0
    assert summary.records_rejected == 0
    assert summary.errors == 0
    assert summary.processed_blocks == 3
    assert read_journal(cfg) == []

    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "empty block(s) in a row" in record.getMessage()
    ]
    # Warned for the 2nd and the 3rd empty reply of the streak.
    assert len(warnings) == 2
    assert "2 empty block(s) in a row" in caplog.text
    assert "3 empty block(s) in a row" in caplog.text

    state = read_state(cfg)
    assert state["next_index"] == 3
    assert state["finished"] is True


# --------------------------------------------------------------------------- #
# 6. failed block
# --------------------------------------------------------------------------- #


def test_failed_block_is_recorded_and_the_run_continues(tmp_path: Path):
    cfg = make_config(tmp_path)

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        if central_id == "B000002":
            raise ModelError("extract failed after 3 attempt(s)")
        block = central_block(window, central_id)
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    extractor = RecordingExtractor(handler)
    _, summary = run_pipeline(cfg, extractor)

    assert summary.errors == 1
    assert summary.processed_blocks == 3
    assert summary.records_accepted == 2
    assert summary.model_calls == 3

    state = read_state(cfg)
    assert state["failed_blocks"] == ["B000002"]
    assert state["next_index"] == 3
    assert state["last_block_id"] == "B000003"

    assert [record["block_id"] for record in read_journal(cfg)] == [
        "B000001",
        "B000003",
    ]


# --------------------------------------------------------------------------- #
# 7./8./9./10. resume and force
# --------------------------------------------------------------------------- #


def test_resume_continues_at_next_index_without_duplicates(tmp_path: Path):
    cfg = make_config(tmp_path, limit=2)
    _, first = run_pipeline(cfg, RecordingExtractor())

    assert first.processed_blocks == 2
    assert first.records_accepted == 2
    state = read_state(cfg)
    assert state["next_index"] == 2
    assert state["finished"] is False
    assert [record["id"] for record in read_journal(cfg)] == ["E000001", "E000002"]

    resumed = replace(cfg, resume=True, limit=None)
    extractor = RecordingExtractor()
    _, second = run_pipeline(resumed, extractor)

    assert [request["central_id"] for request in extractor.requests] == ["B000003"]
    assert second.processed_blocks == 1
    assert second.records_accepted == 1

    records = read_journal(resumed)
    assert [record["id"] for record in records] == ["E000001", "E000002", "E000003"]
    assert len({record["id"] for record in records}) == 3
    assert [record["block_id"] for record in records] == [
        "B000001",
        "B000002",
        "B000003",
    ]

    state = read_state(resumed)
    assert state["next_index"] == 3
    assert state["finished"] is True
    assert state["records"] == 3


def test_resume_with_a_different_model_exits_and_names_the_key(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    incompatible = replace(cfg, resume=True, model="another-model:1b")
    pipeline = Pipeline(
        incompatible, logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    pipeline.extractor = RecordingExtractor()

    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "cannot resume" in message
    assert "model" in message
    assert "another-model:1b" in message
    assert "--force" in message


def test_resume_with_a_different_window_exits_and_names_the_key(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    incompatible = replace(cfg, resume=True, window=cfg.window + 1)
    pipeline = Pipeline(
        incompatible, logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    pipeline.extractor = RecordingExtractor()

    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "options.window" in message
    assert "--force" in message


def test_resume_with_an_older_prompt_version_exits_and_names_the_key(
    tmp_path: Path,
):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    state_path = Path(cfg.state_file)  # type: ignore[arg-type]
    state = read_state(cfg)
    assert state["prompt_version"] == PROMPT_VERSION
    assert PROMPT_VERSION != "4"
    state["prompt_version"] = "4"  # a journal from the previous prompt generation
    StateStore.save(state_path, state)

    incompatible = replace(cfg, resume=True)
    pipeline = Pipeline(
        incompatible, logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    pipeline.extractor = RecordingExtractor()

    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "cannot resume" in message
    assert "prompt_version" in message
    assert "4" in message
    assert "--force" in message


def test_existing_journal_without_resume_or_force_exits(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    pipeline = Pipeline(cfg, logging.getLogger(LOGGER_NAME), None, "20261201_120001")
    pipeline.extractor = RecordingExtractor()

    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "--resume" in message
    assert "--force" in message
    assert str(cfg.data_dir) in message


def test_force_backs_up_journal_and_state_and_restarts_ids(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    journal_path = cfg.journal_file
    state_path = cfg.state_file
    assert journal_path is not None and state_path is not None
    old_journal = Path(journal_path).read_bytes()
    old_state = Path(state_path).read_bytes()

    forced = replace(cfg, force=True)
    extractor = RecordingExtractor()
    _, summary = run_pipeline(forced, extractor)

    backup_dirs = sorted(cfg.data_dir.glob("backup_*"))
    assert len(backup_dirs) == 1
    backup_dir = backup_dirs[0]
    assert (backup_dir / "journal.jsonl").read_bytes() == old_journal
    assert (backup_dir / "state.json").read_bytes() == old_state

    assert summary.records_accepted == 3
    records = read_journal(forced)
    assert [record["id"] for record in records] == ["E000001", "E000002", "E000003"]
    assert read_state(forced)["next_index"] == 3


# --------------------------------------------------------------------------- #
# 11. --retry-failed
# --------------------------------------------------------------------------- #


def test_retry_failed_reprocesses_only_failed_blocks(tmp_path: Path):
    def failing_handler(kind, central_id, window, invalid):  # noqa: ANN001
        if central_id == "B000002":
            raise ModelError("extract failed after 3 attempt(s)")
        block = central_block(window, central_id)
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor(failing_handler))
    assert read_state(cfg)["failed_blocks"] == ["B000002"]

    retry_cfg = replace(cfg, resume=True, retry_failed=True)
    extractor = RecordingExtractor()
    _, summary = run_pipeline(retry_cfg, extractor)

    assert [request["central_id"] for request in extractor.requests] == ["B000002"]
    assert summary.records_accepted == 1
    assert summary.processed_blocks == 1
    state = read_state(retry_cfg)
    assert state["failed_blocks"] == []
    assert state["finished"] is True
    # ``processed`` counts the retried block on top of the three originals and
    # must not be lowered by the final state flush.
    assert state["processed"] == 4

    records = read_journal(retry_cfg)
    # The retried block is appended last, so ids stay sequential while the
    # journal order follows the append (not the block order).
    assert [record["id"] for record in records] == ["E000001", "E000002", "E000003"]
    assert [record["block_id"] for record in records] == [
        "B000001",
        "B000003",
        "B000002",
    ]
    assert len({record["id"] for record in records}) == 3

    # A second --retry-failed with nothing left is a no-op.
    idle = RecordingExtractor()
    _, second = run_pipeline(retry_cfg, idle)
    assert idle.calls == 0
    assert idle.requests == []
    assert second.processed_blocks == 0
    assert read_state(retry_cfg)["failed_blocks"] == []
    assert len(read_journal(retry_cfg)) == 3


# --------------------------------------------------------------------------- #
# 12./13. --limit and --dry-run
# --------------------------------------------------------------------------- #


def test_limit_caps_processed_blocks_and_leaves_run_unfinished(tmp_path: Path):
    cfg = make_config(tmp_path, limit=1)
    _, summary = run_pipeline(cfg, RecordingExtractor())

    assert summary.blocks_total == 3
    assert summary.processed_blocks == 1
    assert summary.records_accepted == 1
    assert len(read_journal(cfg)) == 1

    state = read_state(cfg)
    assert state["next_index"] == 1
    assert state["processed"] == 1
    assert state["finished"] is False


def test_dry_run_builds_blocks_but_writes_no_journal_or_state(tmp_path: Path):
    cfg = make_config(tmp_path, dry_run=True)
    extractor = RecordingExtractor()
    _, summary = run_pipeline(cfg, extractor)

    assert summary.blocks_total == 3
    assert summary.blocks_total > 0
    assert summary.processed_blocks == 0
    assert summary.records_accepted == 0
    assert summary.finished

    assert extractor.calls == 0
    assert extractor.requests == []
    assert extractor.ensure_calls == 0

    assert not Path(cfg.journal_file).exists()
    assert not Path(cfg.state_file).exists()

    blocks_path = cfg.blocks_file
    assert blocks_path is not None
    blocks, _meta = load_blocks(Path(blocks_path))
    assert [block.id for block in blocks] == ["B000001", "B000002", "B000003"]


# --------------------------------------------------------------------------- #
# 14. prompt hygiene
# --------------------------------------------------------------------------- #


def test_journal_never_leaks_into_later_prompts(cfg: Config):
    extractor = RecordingExtractor()
    _, summary = run_pipeline(cfg, extractor)
    assert summary.records_accepted == 3

    records = read_journal(cfg)
    # Windows are clipped to one document, so each prompt sees exactly one block.
    assert [request["window_ids"] for request in extractor.requests] == [
        ["B000001"],
        ["B000002"],
        ["B000003"],
    ]

    for record in records:
        position = next(
            index
            for index, request in enumerate(extractor.requests)
            if request["kind"] == "extract"
            and request["central_id"] == record["block_id"]
        )
        for later in extractor.requests[position + 1:]:
            prompt = str(later["prompt"])
            assert record["summary"] not in prompt
            assert record["text"] not in prompt

    for request in extractor.requests:
        prompt = str(request["prompt"])
        assert "E0000" not in prompt  # journal ids never reach the model
        assert '"id"' not in prompt


# --------------------------------------------------------------------------- #
# 15. resume safety: failed blocks are never silently skipped
# --------------------------------------------------------------------------- #


def failing_block_handler(kind, central_id, window, invalid):  # noqa: ANN001
    """Succeed everywhere except B000002, whose extraction always fails."""

    if central_id == "B000002":
        raise ModelError("extract failed after 3 attempt(s)")
    block = central_block(window, central_id)
    return [
        ModelRecord(
            label="факт",
            summary=f"Знание номер {central_id}",
            text=block.text.strip(),
            block_id=central_id,
        )
    ]


def test_failed_block_leaves_the_state_unfinished(tmp_path: Path):
    cfg = make_config(tmp_path)
    _, summary = run_pipeline(cfg, RecordingExtractor(failing_block_handler))

    assert summary.errors == 1
    state = read_state(cfg)
    assert state["next_index"] == 3
    assert state["failed_blocks"] == ["B000002"]
    # next_index == len(blocks) is not enough: the block was never extracted.
    assert state["finished"] is False


def test_resume_retries_failed_blocks_when_nothing_is_pending(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor(failing_block_handler))
    assert read_state(cfg)["finished"] is False

    resumed = replace(cfg, resume=True)
    extractor = RecordingExtractor()
    _, second = run_pipeline(resumed, extractor)

    # Only --resume was given, yet B000002 is retried automatically.
    assert [request["central_id"] for request in extractor.requests] == ["B000002"]
    assert second.processed_blocks == 1
    assert second.errors == 0

    state = read_state(resumed)
    assert state["failed_blocks"] == []
    assert state["finished"] is True
    records = read_journal(resumed)
    assert [record["id"] for record in records] == ["E000001", "E000002", "E000003"]
    assert [record["block_id"] for record in records] == [
        "B000001",
        "B000003",
        "B000002",
    ]
    assert [record["block_id"] for record in records].count("B000002") == 1


def test_resume_with_a_repeated_failure_keeps_the_run_unfinished(
    tmp_path: Path, caplog
):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor(failing_block_handler))

    resumed = replace(cfg, resume=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, second = run_pipeline(resumed, RecordingExtractor(failing_block_handler))

    assert second.errors == 1
    state = read_state(resumed)
    assert state["failed_blocks"] == ["B000002"]
    assert state["finished"] is False
    assert len(read_journal(resumed)) == 2
    # The pending block is reported, not silently dropped.
    assert "never extracted" in caplog.text
    assert "B000002" in caplog.text


# --------------------------------------------------------------------------- #
# 16. state/journal cross-check
# --------------------------------------------------------------------------- #


def test_resume_refuses_when_the_journal_is_shorter_than_the_state(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())
    assert len(read_journal(cfg)) == 3

    journal_path = cfg.journal_file
    assert journal_path is not None
    Path(journal_path).unlink()

    pipeline = Pipeline(
        replace(cfg, resume=True), logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    pipeline.extractor = RecordingExtractor()
    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert str(journal_path) in message
    assert "0 record(s)" in message
    assert "3" in message  # the stored count
    assert "--force" in message
    assert "restore" in message.lower()


def test_resume_warns_when_the_journal_is_longer_than_the_state(
    tmp_path: Path, caplog
):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    state_path = Path(str(cfg.state_file))
    stored = json.loads(state_path.read_text(encoding="utf-8"))
    stored["records"] = 1  # simulated crash between append and state save
    state_path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")

    resumed = replace(cfg, resume=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(resumed, RecordingExtractor())

    assert "real count" in caplog.text
    state = read_state(resumed)
    assert state["records"] == 3
    assert state["finished"] is True
    assert len(read_journal(resumed)) == 3
    assert summary.errors == 0


def test_resume_warns_when_last_block_id_is_missing_from_the_journal(
    tmp_path: Path, caplog
):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    state_path = Path(str(cfg.state_file))
    stored = json.loads(state_path.read_text(encoding="utf-8"))
    stored["last_block_id"] = "B999999"
    state_path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")

    resumed = replace(cfg, resume=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        run_pipeline(resumed, RecordingExtractor())

    assert "last_block_id=B999999" in caplog.text
    assert "does not occur" in caplog.text


# --------------------------------------------------------------------------- #
# 17. --retry-failed implies resume
# --------------------------------------------------------------------------- #


def test_retry_failed_without_resume_retries_the_block(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor(failing_block_handler))
    assert read_state(cfg)["failed_blocks"] == ["B000002"]

    # No --resume on the command line: --retry-failed alone must be usable.
    retry_cfg = replace(cfg, retry_failed=True)
    assert retry_cfg.resume is False

    extractor = RecordingExtractor()
    _, summary = run_pipeline(retry_cfg, extractor)

    assert [request["central_id"] for request in extractor.requests] == ["B000002"]
    assert summary.errors == 0
    state = read_state(retry_cfg)
    assert state["failed_blocks"] == []
    assert state["finished"] is True
    assert len(read_journal(retry_cfg)) == 3


# --------------------------------------------------------------------------- #
# 18. canonical blocks_sha256
# --------------------------------------------------------------------------- #


def test_resume_accepts_rebuilt_blocks_with_identical_content(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    blocks_path = Path(str(cfg.blocks_file))
    before = blocks_path.read_bytes()

    # Rebuild the same blocks with a different (volatile) created_at: the old
    # byte hash changed, the content digest does not.
    blocks, meta = build_blocks(cfg.input_paths, cfg)
    meta = dict(meta, created_at="2000-01-01T00:00:00+00:00")
    save_blocks(blocks_path, blocks, meta)
    assert blocks_path.read_bytes() != before
    assert read_state(cfg)["blocks_sha256"] == blocks_content_digest(cfg)

    resumed = replace(cfg, resume=True)
    extractor = RecordingExtractor()
    _, summary = run_pipeline(resumed, extractor)

    assert extractor.calls == 0
    assert summary.errors == 0
    assert read_state(resumed)["finished"] is True
    assert len(read_journal(resumed)) == 3


def test_changed_block_text_makes_resume_incompatible(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    blocks_path = Path(str(cfg.blocks_file))
    payload = json.loads(blocks_path.read_text(encoding="utf-8"))
    payload["blocks"][1]["text"] += " Дополнительное предложение."
    blocks_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    pipeline = Pipeline(
        replace(cfg, resume=True), logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    pipeline.extractor = RecordingExtractor()
    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "blocks_sha256" in message
    assert "--force" in message


# --------------------------------------------------------------------------- #
# 19. stale blocks.json belongs to other inputs
# --------------------------------------------------------------------------- #


def test_stale_blocks_are_rebuilt_for_different_inputs(tmp_path: Path, caplog):
    doc_a = write_documents(tmp_path / "input_a", {"algebra_7.md": DOCUMENTS["algebra_7.md"]})
    doc_b = write_documents(tmp_path / "input_b", {"physics_9.md": DOCUMENTS["physics_9.md"]})
    base = make_config(tmp_path)

    # Build blocks.json from A without touching the journal (dry run).
    run_pipeline(replace(base, input_paths=[doc_a], dry_run=True), RecordingExtractor())
    blocks_path = Path(str(base.blocks_file))
    assert "algebra_7.md" in blocks_path.read_text(encoding="utf-8")

    cfg_b = replace(base, input_paths=[doc_b])
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(cfg_b, RecordingExtractor())

    assert "different inputs" in caplog.text
    assert "physics_9.md" in blocks_path.read_text(encoding="utf-8")
    assert summary.blocks_total == 1
    records = read_journal(cfg_b)
    assert len(records) == 1
    assert records[0]["position"]["doc"] == "physics_9.md"


def test_stale_blocks_with_resume_exit(tmp_path: Path):
    doc_a = write_documents(tmp_path / "input_a", {"algebra_7.md": DOCUMENTS["algebra_7.md"]})
    doc_b = write_documents(tmp_path / "input_b", {"physics_9.md": DOCUMENTS["physics_9.md"]})
    base = make_config(tmp_path)
    run_pipeline(replace(base, input_paths=[doc_a], dry_run=True), RecordingExtractor())

    cfg_b = replace(base, input_paths=[doc_b], resume=True)
    pipeline = Pipeline(cfg_b, logging.getLogger(LOGGER_NAME), None, "20261201_120001")
    pipeline.extractor = RecordingExtractor()
    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "different inputs" in message
    assert "--rebuild-blocks" in message
    assert "--force" in message


def test_edited_input_file_rebuilds_stale_blocks(tmp_path: Path, caplog):
    cfg = make_config(tmp_path)
    run_pipeline(replace(cfg, dry_run=True), RecordingExtractor())
    blocks_path = Path(str(cfg.blocks_file))
    before = blocks_path.read_text(encoding="utf-8")

    document = Path(str(cfg.input_paths[0])) / "algebra_7.md"
    document.write_text(
        document.read_text(encoding="utf-8")
        + "\nПризнак делимости на 11: число делится на 11, если разность сумм "
        "цифр на чётных и нечётных местах делится на 11.\n",
        encoding="utf-8",
        newline="\n",
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(replace(cfg, dry_run=True), RecordingExtractor())

    assert "stale" in caplog.text
    assert "changed since blocks.json was written" in caplog.text
    after = blocks_path.read_text(encoding="utf-8")
    assert after != before
    assert "делимости на 11" in after
    assert summary.blocks_total >= 1


def test_edited_input_file_makes_resume_refuse(tmp_path: Path):
    cfg = make_config(tmp_path)
    run_pipeline(cfg, RecordingExtractor())

    document = Path(str(cfg.input_paths[0])) / "algebra_7.md"
    document.write_text(
        document.read_text(encoding="utf-8") + "\nНовый абзац после прогона.\n",
        encoding="utf-8",
        newline="\n",
    )

    pipeline = Pipeline(
        replace(cfg, resume=True), logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    pipeline.extractor = RecordingExtractor()
    with pytest.raises(SystemExit) as excinfo:
        pipeline.run()

    message = str(excinfo.value)
    assert "changed since blocks.json was written" in message
    assert "--rebuild-blocks" in message
    assert "--force" in message


# --------------------------------------------------------------------------- #
# 20. the empty streak counts empty replies, not rejected records
# --------------------------------------------------------------------------- #


def test_rejected_reply_resets_the_empty_streak(tmp_path: Path, caplog):
    cfg = make_config(tmp_path, empty_streak_warn=2)

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        if central_id == "B000001":
            return []
        block = central_block(window, central_id)
        # A structurally impossible answer: E_BLOCK_UNKNOWN, not repairable.
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id="B999999",
            )
        ]

    extractor = RecordingExtractor(handler)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _, summary = run_pipeline(cfg, extractor)

    assert summary.empty_blocks == 1
    assert summary.records_rejected == 2
    assert summary.records_accepted == 0
    # Streak: empty (1) -> rejected resets (0) -> rejected resets (0): no warning.
    assert "empty block(s) in a row" not in caplog.text
    assert extractor.repairs == 0  # E_BLOCK_UNKNOWN is not repairable


# --------------------------------------------------------------------------- #
# 21. a prompt that cannot be built fails one block, not the run
# --------------------------------------------------------------------------- #


def test_prompt_value_error_fails_the_block_and_keeps_the_run_alive(tmp_path: Path):
    cfg = make_config(tmp_path)

    def handler(kind, central_id, window, invalid):  # noqa: ANN001
        if central_id == "B000002":
            raise ValueError("empty window: no blocks to send")
        block = central_block(window, central_id)
        return [
            ModelRecord(
                label="факт",
                summary=f"Знание номер {central_id}",
                text=block.text.strip(),
                block_id=central_id,
            )
        ]

    _, summary = run_pipeline(cfg, RecordingExtractor(handler))

    assert summary.errors == 1
    assert summary.processed_blocks == 3
    assert summary.records_accepted == 2
    assert [record["block_id"] for record in read_journal(cfg)] == [
        "B000001",
        "B000003",
    ]
    state = read_state(cfg)
    assert state["failed_blocks"] == ["B000002"]
    assert state["finished"] is False


class ResolvingExtractor(RecordingExtractor):
    """RecordingExtractor whose ``ensure_model`` fills ``cfg.model`` like the real one."""

    def __init__(self, cfg: Config, model: str = "server/model.gguf") -> None:
        super().__init__()
        self._cfg = cfg
        self._resolved_model = model

    def ensure_model(self) -> None:
        super().ensure_model()
        self._cfg.model = self._resolved_model


def test_model_is_resolved_before_state_is_written_and_compared(tmp_path: Path):
    cfg = make_config(tmp_path, model="")
    first_pipeline = Pipeline(
        cfg, logging.getLogger(LOGGER_NAME), None, "20261201_120000"
    )
    first_pipeline.extractor = ResolvingExtractor(cfg)

    first_pipeline.run()

    assert cfg.model == "server/model.gguf"
    assert read_state(cfg)["model"] == "server/model.gguf"

    # The user still passes no --model; resolving from the server before the
    # resume compatibility check must reproduce the stored id.
    resume_cfg = replace(cfg, model="", resume=True)
    second_extractor = ResolvingExtractor(resume_cfg)
    second_pipeline = Pipeline(
        resume_cfg, logging.getLogger(LOGGER_NAME), None, "20261201_120001"
    )
    second_pipeline.extractor = second_extractor
    summary = second_pipeline.run()

    assert second_extractor.ensure_calls == 1
    assert resume_cfg.model == "server/model.gguf"
    assert summary.errors == 0
    assert read_state(resume_cfg)["finished"] is True


def test_a_prompt_failure_before_the_request_counts_no_model_call(tmp_path: Path):
    class PromptBreakingExtractor:
        """Fails like ``build_user_prompt`` raising before ``client.chat``."""

        calls = 0

        def ensure_model(self) -> None:
            pass

        def extract(self, window, central_id):  # noqa: ANN001
            raise ValueError("empty window: no blocks to send")

        def repair(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError("a prompt failure must not trigger repair")

    _, summary = run_pipeline(make_config(tmp_path), PromptBreakingExtractor())

    assert summary.model_calls == 0
    assert summary.errors == 3
    assert summary.processed_blocks == 3