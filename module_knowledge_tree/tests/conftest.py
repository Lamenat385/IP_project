"""Shared pytest setup for ``module_knowledge_tree``.

The module is imported as ``source.kb.*``: ``source/`` is a plain package next
to the tests, not an installed distribution.  Adding the module root to
``sys.path`` makes ``import source.kb.store`` work regardless of the directory
pytest was started from.
"""

from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))
