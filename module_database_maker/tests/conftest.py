"""Shared fixtures for the ``module_database_maker`` test suite.

The module is imported as ``source.*`` because that is the layout used by the
project itself (``source/`` is a plain package next to the tests, not an
installed distribution).  Inserting the module root into ``sys.path`` here makes
``import source.blocks`` work no matter which directory pytest was started from
and regardless of the detected rootdir.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from source.config import Config  # noqa: E402  (after sys.path setup)
from source.schema import Block  # noqa: E402


@pytest.fixture
def config_factory(tmp_path: Path):
    """Build a :class:`Config` whose every path points inside ``tmp_path``."""

    def make(**overrides: object) -> Config:
        overrides.setdefault("data_dir", tmp_path)
        return Config(**overrides)

    return make


@pytest.fixture
def make_block():
    """Build a :class:`Block` for extraction/validation/prompt tests."""

    def factory(
        block_id: str,
        text: str,
        *,
        order: int | None = None,
        doc: str = "algebra_7.md",
        heading_path: tuple[str, ...] = (),
        char_start: int = 0,
        line_start: int = 1,
    ) -> Block:
        if order is None:
            order = int(block_id[1:])
        return Block(
            id=block_id,
            order=order,
            doc=doc,
            heading_path=tuple(heading_path),
            char_start=char_start,
            char_end=char_start + len(text),
            line_start=line_start,
            line_end=line_start + text.count("\n"),
            tokens_est=max(1, math.ceil(len(text) / 3.3)),
            text=text,
        )

    return factory