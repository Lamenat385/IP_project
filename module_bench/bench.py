"""CLI-точка входа модуля бенчмарка.

Примеры::

    python bench.py validate
    python bench.py stats
    python bench.py pipeline --dry-run --limit 3   # проверка конвейера без модели
    python bench.py pipeline --configs clean rag db  # реальный прогон (нужен llama.cpp)
"""

from __future__ import annotations

import sys

from source.bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
