"""Module entrypoint for the knowledge tree CLI.

Run from the module directory (``module_database_maker``)::

    python kb.py --help
"""

from __future__ import annotations

import sys

from source.kb.cli import main

if __name__ == "__main__":
    sys.exit(main())
