"""CLI entrypoint for the recursive LLM search over the knowledge tree.

Run from the ``module_tools`` directory::

    python search.py "как умножать матрицы"
    python search.py --db ..\\module_database_maker\\data\\knowledge.db "правила де Моргана"

See ``README.md`` for all flags and the Python API.
"""

from __future__ import annotations

import sys

from source.tools.cli import main

if __name__ == "__main__":
    sys.exit(main())
