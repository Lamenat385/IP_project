"""Entry point of the IP Project web dashboard.

Run (from any directory)::

    python module_web/app.py
    python module_web/app.py --port 8765 --open
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Sequence

from source.web.paths import DEFAULT_LLM_URL, WEB_DATA_DIR
from source.web.server import WebApp, create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="module_web",
        description=(
            "Веб-дашборд IP_project: поиск PDF (module_searcher), очистка и журнал "
            "(module_pdf2md + module_database_maker) и аналитика дерева знаний."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="адрес прослушивания (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="порт (default: 8765)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=WEB_DATA_DIR,
        help="папка состояния дашборда: пресеты и логи заданий (default: module_web/data)",
    )
    parser.add_argument(
        "--llm-url",
        default=DEFAULT_LLM_URL,
        help="URL llama.cpp для индикатора статуса (default: http://127.0.0.1:8080)",
    )
    parser.add_argument("--open", action="store_true", help="открыть браузер после запуска")
    parser.add_argument("--verbose", action="store_true", help="подробные логи HTTP-запросов")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        app = WebApp(data_dir=args.data_dir, llm_url=args.llm_url)
        server = create_server(args.host, args.port, app=app)
    except OSError as exc:
        print(f"error: не удалось запустить сервер на {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 2

    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"IP Project dashboard: {url}")
    print("Ctrl+C — остановить сервер")
    sys.stdout.flush()

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nостановка...")
    finally:
        app.jobs.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
