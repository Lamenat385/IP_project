"""MCP server entrypoint: recursive LLM search over the knowledge tree.

The server speaks MCP over stdio (newline-delimited JSON-RPC 2.0); stdout is
reserved for protocol messages, diagnostics go to stderr.  Example MCP client
configuration is in ``README.md``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from source.tools.llm import LLM
from source.tools.mcp import MCPSearchServer, serve_stdio

_DEFAULT_DB = (
    Path(__file__).resolve().parent.parent
    / "module_database_maker"
    / "data"
    / "knowledge.db"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp_server.py",
        description=(
            "MCP-сервер (stdio) с инструментом search_knowledge: рекурсивный "
            "LLM-поиск по дереву знаний."
        ),
    )
    parser.add_argument(
        "--db",
        default=str(_DEFAULT_DB),
        help="файл knowledge.db (по умолчанию ../module_database_maker/data/knowledge.db)",
    )
    parser.add_argument("--llm-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="", help="id модели; пусто — первая в /v1/models")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="WARNING",
        help="уровень логирования в stderr",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    llm = LLM(
        base_url=args.llm_url,
        model=args.model,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    server = MCPSearchServer(args.db, llm)
    try:
        return serve_stdio(server)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
