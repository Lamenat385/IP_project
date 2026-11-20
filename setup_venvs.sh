#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for module_dir in "$ROOT_DIR"/module_*/; do
    requirements="$module_dir/requirements.txt"

    if [[ ! -f "$requirements" ]]; then
        echo "Пропуск $module_dir: requirements.txt не найден"
        continue
    fi

    echo "Настройка $module_dir"
    python3 -m venv "$module_dir/.venv"
    "$module_dir/.venv/bin/python" -m pip install -r "$requirements"
done

echo "Все виртуальные окружения настроены."
