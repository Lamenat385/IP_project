"""HTTP layer of the dashboard: stdlib ThreadingHTTPServer + JSON API."""

from __future__ import annotations

import json
import logging
import mimetypes
import sqlite3
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from . import analytics, kbops, pipeline, searcher, workspace
from .jobs import JobConflictError, JobManager
from .paths import (
    DEFAULT_LLM_URL,
    MODULE_DB_MAKER,
    MODULE_PDF2MD,
    MODULE_SEARCHER,
    REPO_ROOT,
    STATIC_DIR,
    WEB_DATA_DIR,
    WEB_DIR,
    display_path,
    module_python,
    resolve_path,
)
from .presets import PresetStore
from .validation import SettingsError

logger = logging.getLogger("module_web")

_SUPPORTED_LABELS = {"", "факт", "закон", "умение"}


class HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _as_int(value: Any, label: str, *, default: int, minimum: int, maximum: int) -> int:
    if value is None or value == "":
        return default
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise HttpError(400, f"параметр «{label}» должен быть целым числом") from exc
    if number < minimum or number > maximum:
        raise HttpError(400, f"параметр «{label}» должен быть в диапазоне {minimum}..{maximum}")
    return number


class WebApp:
    """Route dispatcher and state holder for one dashboard server."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        llm_url: str = DEFAULT_LLM_URL,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else WEB_DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.presets = PresetStore(self.data_dir / "presets.json")
        self.jobs = JobManager(self.data_dir)
        self.llm_url = llm_url or DEFAULT_LLM_URL
        workspace.ensure()

    # ------------------------------------------------------------- dispatch
    def dispatch(
        self,
        method: str,
        raw_path: str,
        query: dict[str, list[str]],
        body: Any,
    ) -> tuple[int, Any]:
        path = unquote(raw_path)
        q = lambda key, default=None: (query.get(key) or [default])[0]  # noqa: E731

        # --- status -----------------------------------------------------
        if method == "GET" and path == "/api/status":
            probe_url = q("llm_url") or self.llm_url
            llm = searcher.probe_llm(str(probe_url), timeout=1.5)
            modules = {}
            for name, directory in (
                ("searcher", MODULE_SEARCHER),
                ("pdf2md", MODULE_PDF2MD),
                ("db_maker", MODULE_DB_MAKER),
            ):
                venv_dir = directory / ".venv"
                modules[name] = {
                    "dir": str(directory),
                    "display_dir": str(directory.relative_to(REPO_ROOT))
                    if directory.is_relative_to(REPO_ROOT)
                    else str(directory),
                    "python": module_python(directory),
                    "has_venv": venv_dir.exists(),
                }
            return 200, {
                "app": "IP Project Dashboard",
                "version": "0.1.0",
                "repo_root": str(REPO_ROOT),
                "web_dir": str(WEB_DIR),
                "llm": llm,
                "modules": modules,
            }

        # --- searcher ---------------------------------------------------
        if method == "GET" and path == "/api/searcher/schema":
            return 200, searcher.schema()
        if method == "GET" and path == "/api/searcher/themes":
            return 200, searcher.themes_info(q("file"))
        if method == "PUT" and path == "/api/searcher/themes":
            if not isinstance(body, dict):
                raise HttpError(400, "ожидался JSON-объект")
            file_value = body.get("file")
            target = (
                resolve_path(file_value, base_dir=MODULE_SEARCHER)
                if file_value
                else None
            )
            themes_value = body.get("themes")
            if themes_value is None:
                themes_value = body.get("text") or ""
            if isinstance(themes_value, str):
                lines = themes_value.splitlines()
            else:
                lines = themes_value
            return 200, searcher.write_themes(lines, target)
        if method == "GET" and path == "/api/searcher/overview":
            return 200, searcher.overview(
                themes_file=q("themes_file"),
                download_dir=q("download_dir"),
                log_dir=q("log_dir"),
            )
        if method == "GET" and path.startswith("/api/searcher/runs/"):
            run_id = path[len("/api/searcher/runs/") :]
            return 200, searcher.run_details(q("log_dir"), run_id, tail=300)
        if method == "POST" and path == "/api/searcher/run":
            if not isinstance(body, dict):
                raise HttpError(400, "ожидался JSON-объект")
            raw_settings = body.get("settings", body)
            values = searcher.normalize_settings(raw_settings)
            themes_path = Path(values["themes_file"])
            if not themes_path.exists():
                raise HttpError(400, f"файл тем не найден: {themes_path}")
            if not searcher.read_themes(themes_path):
                raise HttpError(400, "список тем пуст — добавьте хотя бы одну тему")
            step = searcher.build_command(values)
            job = self.jobs.start(
                label="module_searcher: поиск PDF",
                tab="searcher",
                kind="run",
                steps=[step],
                meta={
                    "themes_file": values["themes_file"],
                    "download_dir": values["download_dir"],
                    "log_dir": values["log_dir"],
                    "dry_run": values["dry_run"],
                    "themes_count": len(searcher.read_themes(themes_path)),
                },
            )
            return 202, {"job": job}

        # --- cleanup & journal -----------------------------------------
        if method == "GET" and path == "/api/cleanup/schema":
            return 200, pipeline.cleanup_schema()
        if method == "GET" and path == "/api/journal/schema":
            return 200, pipeline.journal_schema()
        if method == "GET" and path == "/api/journal/overview":
            if q("data_dir") or q("state") or q("blocks"):
                return 200, pipeline.journal_overview(
                    data_dir=q("data_dir"),
                    journal=q("journal"),
                    state=q("state"),
                    blocks=q("blocks"),
                )
            journal_id = q("journal")
            if journal_id:
                try:
                    return 200, workspace.journal_overview_by_id(journal_id)
                except ValueError as exc:
                    raise HttpError(400, str(exc)) from exc
                except FileNotFoundError as exc:
                    raise HttpError(404, str(exc)) from exc
            return 200, pipeline.journal_overview()
        if method == "GET" and path == "/api/workspace":
            return 200, workspace.workspace_overview()
        if method == "POST" and path == "/api/pipeline/run":
            if not isinstance(body, dict):
                raise HttpError(400, "ожидался JSON-объект")
            mode = str(body.get("mode") or "").strip().lower()
            if mode not in ("cleanup", "journal", "both"):
                raise HttpError(400, "режим должен быть cleanup, journal или both")
            cleanup_raw = body.get("cleanup") or {}
            journal_raw = body.get("journal") or {}
            if not isinstance(cleanup_raw, dict) or not isinstance(journal_raw, dict):
                raise HttpError(400, "настройки должны быть объектами")
            workspace.ensure()

            def make_cleanup_step() -> dict[str, Any]:
                if not workspace.list_pdfs():
                    raise HttpError(
                        400,
                        "В workspace/pdfs нет PDF — сначала выполните поиск PDF во вкладке «Поиск PDF».",
                    )
                merged = {
                    **cleanup_raw,
                    "inputs": [str(workspace.pdfs_dir())],
                    "output": str(workspace.cleaned_file()),
                    "format": "md",
                    "recursive": False,
                    "split": False,
                    "title": "",
                    "cache_dir": str(workspace.docling_cache_dir()),
                }
                return pipeline.build_cleanup_command(merged, check_paths=True)

            def make_journal_step(journal_id: str, *, cleaned_ready: bool) -> dict[str, Any]:
                cleaned = workspace.cleaned_file()
                if cleaned_ready and not cleaned.exists():
                    raise HttpError(
                        400,
                        "Очищенный текст ещё не создан — сначала выполните очистку PDF.",
                    )
                journal_dir = workspace.journal_dir(journal_id)
                merged = {
                    **journal_raw,
                    "inputs": [str(cleaned)],
                    "data_dir": str(journal_dir),
                    "recursive": False,
                    "blocks_file": "",
                    "journal_file": "",
                    "state_file": "",
                    "log_dir": "",
                    "resume": False,
                    "force": False,
                    "rebuild_blocks": False,
                    "retry_failed": False,
                    "dry_run": bool(journal_raw.get("dry_run", False)),
                    "log_level": str(journal_raw.get("log_level", "INFO")),
                }
                return pipeline.build_journal_command(merged, check_paths=cleaned_ready)

            cleaned_path = str(workspace.cleaned_file())
            if mode == "cleanup":
                step = make_cleanup_step()
                job = self.jobs.start(
                    label="PDF → очищенный текст",
                    tab="journal",
                    kind="cleanup",
                    steps=[step],
                    meta={"mode": mode, "output": cleaned_path},
                )
                return 202, {"job": job}
            if mode == "journal":
                journal_id = workspace.new_journal_id()
                step = make_journal_step(journal_id, cleaned_ready=True)
                job = self.jobs.start(
                    label=f"Новый журнал: {journal_id}",
                    tab="journal",
                    kind="journal",
                    steps=[step],
                    meta={
                        "mode": mode,
                        "journal_id": journal_id,
                        "journal_dir": str(workspace.journal_dir(journal_id)),
                        "data_dir": str(workspace.journal_dir(journal_id)),
                        "output": cleaned_path,
                    },
                )
                return 202, {"job": job}

            # both: cleanup first, then a new journal from its output
            cleanup_step = make_cleanup_step()
            journal_id = workspace.new_journal_id()
            journal_step = make_journal_step(journal_id, cleaned_ready=False)
            job = self.jobs.start(
                label=f"Очистка PDF → новый журнал {journal_id}",
                tab="journal",
                kind="both",
                steps=[cleanup_step, journal_step],
                meta={
                    "mode": mode,
                    "output": cleaned_path,
                    "journal_input": cleaned_path,
                    "journal_id": journal_id,
                    "journal_dir": str(workspace.journal_dir(journal_id)),
                    "data_dir": str(workspace.journal_dir(journal_id)),
                },
            )
            return 202, {"job": job}

        # --- knowledge DB ----------------------------------------------
        if method == "GET" and path == "/api/kb/schema":
            return 200, kbops.schema()
        if method == "GET" and path == "/api/kb/databases":
            default_db = workspace.default_database_path()
            default_combined = workspace.default_combined_path()
            return 200, {
                "databases": kbops.list_databases(),
                "journals": kbops.list_journals(),
                "default_db": str(default_db),
                "default_db_display": display_path(default_db),
                "default_combined": str(default_combined),
                "default_combined_display": display_path(default_combined),
                "data_dir": str(workspace.databases_dir()),
                "data_dir_display": display_path(workspace.databases_dir()),
                "workspace": str(workspace.get_root()),
                "workspace_display": display_path(workspace.get_root()),
            }
        if method == "GET" and path in (
            "/api/kb/analytics",
            "/api/kb/check",
            "/api/kb/search",
            "/api/kb/node",
            "/api/kb/record",
        ):
            db_path = self._resolve_db(q("db"))
            if path == "/api/kb/analytics":
                try:
                    return 200, analytics.analyze_database(db_path)
                except analytics.AnalyticsError as exc:
                    raise HttpError(404 if "не найдена" in str(exc) else 400, str(exc)) from exc
            if path == "/api/kb/check":
                try:
                    issues = analytics.check_database(db_path, include_fts=True)
                except analytics.AnalyticsError as exc:
                    raise HttpError(404 if "не найдена" in str(exc) else 400, str(exc)) from exc
                return 200, {
                    "db": str(db_path),
                    "ok": not issues,
                    "issues": issues,
                }
            if path == "/api/kb/search":
                text = str(q("query") or "").strip()
                if not text:
                    raise HttpError(400, "пустой поисковый запрос")
                limit = _as_int(q("limit"), "limit", default=20, minimum=1, maximum=100)
                label = str(q("label") or "").strip()
                if label not in _SUPPORTED_LABELS:
                    raise HttpError(400, "метка должна быть факт, закон или умение")
                try:
                    payload = analytics.search_database(
                        db_path,
                        text,
                        limit=limit,
                        label=label or None,
                    )
                    payload["db"] = str(db_path)
                    return 200, payload
                except analytics.AnalyticsError as exc:
                    raise HttpError(404 if "не найдена" in str(exc) else 400, str(exc)) from exc
            if path == "/api/kb/node":
                node_id = _as_int(q("id"), "id", default=-1, minimum=1, maximum=10**9)
                if node_id < 1:
                    raise HttpError(400, "не указан id узла")
                try:
                    payload = analytics.node_details(db_path, node_id)
                    payload["db"] = str(db_path)
                    return 200, payload
                except analytics.AnalyticsError as exc:
                    status = 404 if ("не найден" in str(exc) or "не найдена" in str(exc)) else 400
                    raise HttpError(status, str(exc)) from exc
            # record
            uid = str(q("uid") or "").strip()
            if not uid:
                raise HttpError(400, "не указан uid записи")
            try:
                payload = analytics.record_details(db_path, uid)
                payload["db"] = str(db_path)
                return 200, payload
            except analytics.AnalyticsError as exc:
                status = 404 if ("не найден" in str(exc) or "не найдена" in str(exc)) else 400
                raise HttpError(status, str(exc)) from exc
        if method == "POST" and path == "/api/kb/run":
            if not isinstance(body, dict):
                raise HttpError(400, "ожидался JSON-объект")
            operation = str(body.get("operation") or "").strip().lower()
            if operation not in ("build", "add", "merge"):
                raise HttpError(400, "операция должна быть build, add или merge")
            raw_params = body.get("params") or {}
            if not isinstance(raw_params, dict):
                raise HttpError(400, "параметры операции должны быть объектом")
            params = dict(raw_params)
            workspace.ensure()
            if operation == "build":
                params.setdefault("db", str(workspace.default_database_path()))
            elif operation == "merge":
                params.setdefault("out", str(workspace.default_combined_path()))
            refs = params.get("journals")
            if isinstance(refs, list):
                resolved: list[str] = []
                for ref in refs:
                    text = str(ref or "").strip()
                    if not text:
                        continue
                    if Path(text).exists():
                        resolved.append(text)
                        continue
                    try:
                        candidate = workspace.journal_dir(text) / "journal.jsonl"
                    except ValueError:
                        resolved.append(text)
                        continue
                    resolved.append(str(candidate) if candidate.exists() else text)
                params["journals"] = resolved
            step = kbops.build_command(operation, params)
            job = self.jobs.start(
                label=step["name"],
                tab="db",
                kind=operation,
                steps=[step],
                meta=step.get("meta") or {"operation": operation},
            )
            return 202, {"job": job}

        # --- jobs -------------------------------------------------------
        if method == "GET" and path == "/api/jobs":
            tab = q("tab")
            limit = _as_int(q("limit"), "limit", default=20, minimum=1, maximum=100)
            return 200, {"jobs": self.jobs.list(tab=tab or None, limit=limit)}
        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            if method != "POST":
                raise HttpError(405, "метод не поддерживается")
            job_id = path[len("/api/jobs/") : -len("/cancel")].strip("/")
            try:
                return 200, {"job": self.jobs.cancel(job_id)}
            except KeyError as exc:
                raise HttpError(404, f"задание не найдено: {job_id}") from exc
        if method == "GET" and path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            if not job_id or "/" in job_id:
                raise HttpError(404, "неизвестный маршрут")
            tail = _as_int(q("tail"), "tail", default=400, minimum=0, maximum=5000)
            try:
                return 200, {"job": self.jobs.get(job_id, tail=tail)}
            except KeyError as exc:
                raise HttpError(404, f"задание не найдено: {job_id}") from exc

        # --- presets ----------------------------------------------------
        if method == "GET" and path == "/api/presets":
            scope = str(q("scope") or "").strip()
            if not scope:
                raise HttpError(400, "не указан scope")
            try:
                return 200, {"scope": scope, "presets": self.presets.list(scope)}
            except ValueError as exc:
                raise HttpError(400, str(exc)) from exc
        if method == "POST" and path == "/api/presets":
            if not isinstance(body, dict):
                raise HttpError(400, "ожидался JSON-объект")
            scope = str(body.get("scope") or "").strip()
            try:
                self.presets.save(scope, body.get("name", ""), body.get("values") or {})
                return 200, {"scope": scope, "presets": self.presets.list(scope)}
            except ValueError as exc:
                raise HttpError(400, str(exc)) from exc
        if method == "DELETE" and path == "/api/presets":
            scope = str(q("scope") or "").strip()
            name = str(q("name") or "").strip()
            if not scope or not name:
                raise HttpError(400, "нужны scope и name")
            try:
                deleted = self.presets.delete(scope, name)
                return 200, {
                    "scope": scope,
                    "deleted": deleted,
                    "presets": self.presets.list(scope),
                }
            except ValueError as exc:
                raise HttpError(400, str(exc)) from exc

        # --- static/index is handled outside dispatch -------------------
        if path.startswith("/api/"):
            raise HttpError(404, f"неизвестный API-маршрут: {path}")
        raise HttpError(404, "не найдено")

    @staticmethod
    def _resolve_db(value: Any) -> Path:
        if value is None or not str(value).strip():
            return workspace.default_database_path()
        try:
            return resolve_path(value, base_dir=MODULE_DB_MAKER)
        except ValueError as exc:
            raise HttpError(400, str(exc)) from exc


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: WebApp) -> None:
        self.app = app
        super().__init__(address, DashboardHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Browsers routinely reset keep-alive sockets; do not print tracebacks
        # for ordinary disconnects, only log real server errors.
        exc = sys.exc_info()[1]
        if isinstance(
            exc,
            (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError),
        ):
            logger.debug("connection closed by %s: %s", client_address, exc)
            return
        super().handle_error(request, client_address)


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "IPDashboard/0.1"
    protocol_version = "HTTP/1.1"

    # Quiet request logs by default (polling would spam stderr).
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logging.getLogger("module_web.http").debug(
            "%s - %s", self.address_string(), format % args
        )

    def _send_bytes(
        self,
        data: bytes,
        *,
        status: int = 200,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def _send_json(self, status: int, payload: Any, *, head_only: bool = False) -> None:
        data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send_bytes(data, status=status, head_only=head_only)

    def _read_body(self) -> Any:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return None
        try:
            length = int(raw_length)
        except ValueError:
            raise HttpError(400, "некорректный Content-Length") from None
        if length < 0 or length > 2 * 1024 * 1024:
            raise HttpError(413, "слишком большой запрос")
        if length == 0:
            return None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise HttpError(400, f"некорректный JSON: {exc}") from exc

    def _serve_static(self, path: str, *, head_only: bool = False) -> bool:
        if path in ("/", "/index.html"):
            target = STATIC_DIR / "index.html"
        elif path.startswith("/static/"):
            rel = path[len("/static/") :]
            if not rel or rel.endswith("/"):
                return False
            target = (STATIC_DIR / rel).resolve()
            try:
                target.relative_to(STATIC_DIR.resolve())
            except ValueError:
                return False
        elif path == "/favicon.ico":
            self._send_bytes(b"", status=204, content_type="image/x-icon", head_only=head_only)
            return True
        else:
            return False
        if not target.exists() or not target.is_file():
            return False
        try:
            data = target.read_bytes()
        except OSError:
            return False
        mime, _encoding = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "text/javascript"
        elif target.suffix == ".css":
            mime = "text/css"
        elif target.suffix == ".html":
            mime = "text/html"
        if mime is None:
            mime = "application/octet-stream"
        if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
            mime = f"{mime}; charset=utf-8"
        self._send_bytes(data, content_type=mime, head_only=head_only)
        return True

    def _handle(self, method: str, *, head_only: bool = False) -> None:
        app: WebApp = self.server.app  # type: ignore[attr-defined]
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        try:
            if method == "GET" and not path.startswith("/api/"):
                if self._serve_static(path, head_only=head_only):
                    return
                if path != "/favicon.ico":
                    self._send_json(404, {"error": "не найдено"}, head_only=head_only)
                return
            body = None
            if method in ("POST", "PUT", "PATCH"):
                body = self._read_body()
            status, payload = app.dispatch(method, path, query, body)
            self._send_json(status, payload, head_only=head_only)
        except HttpError as exc:
            self._send_json(exc.status, {"error": exc.message}, head_only=head_only)
        except JobConflictError as exc:
            self._send_json(409, {"error": str(exc)}, head_only=head_only)
        except SettingsError as exc:
            self._send_json(400, {"error": str(exc)}, head_only=head_only)
        except FileNotFoundError as exc:
            self._send_json(404, {"error": str(exc)}, head_only=head_only)
        except sqlite3.Error as exc:
            self._send_json(400, {"error": f"ошибка SQLite: {exc}"}, head_only=head_only)
        except (ValueError, KeyError) as exc:
            self._send_json(400, {"error": str(exc)}, head_only=head_only)
        except Exception as exc:  # noqa: BLE001 - API must always return JSON
            logger.error("unhandled error on %s %s: %s", method, self.path, exc)
            logger.debug("%s", traceback.format_exc())
            self._send_json(500, {"error": f"внутренняя ошибка сервера: {exc}"}, head_only=head_only)

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("GET", head_only=True)

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    app: WebApp | None = None,
    data_dir: Path | None = None,
) -> DashboardHTTPServer:
    application = app or WebApp(data_dir=data_dir)
    server = DashboardHTTPServer((host, int(port)), application)
    return server
