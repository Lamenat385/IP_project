# AGENTS.md

## Repo layout

Single git repo at the root; each module is self-contained with its own
`requirements.txt`, `source/`, and (locally) `.venv/`. There is **no** root
virtualenv, test suite, linter, formatter, or CI. Do not invent commands.

- `module_searcher/` — implemented: DuckDuckGo search + llama.cpp relevance filter
  (OpenAI-compatible HTTP) + PDF download/scan detection. Entrypoint `run.py`.
- `module_pdf2md/` — implemented: PDF → one cleaned `.md`/`.txt` (`docconvert`).
- `module_database_maker/` — implemented: extracted textbook text → append-only
  `journal.jsonl` of atomic records via a local llama.cpp server
  (OpenAI-compatible HTTP API at `http://127.0.0.1:8080`), plus a semantic
  knowledge tree in SQLite (`kb.py`: `build`/`add`/`merge` + `outline`/`show`/
  `find`/`record`). Entrypoints `run.py`, `review.py` and `kb.py`; tree docs in
  `KB.md` and `KB_CONTRACT.md`.
- `module_tools/` — implemented: recursive LLM-guided search over the knowledge
  tree (`search.py`) and a stdio MCP server exposing it as `search_knowledge`
  (`mcp_server.py`): the model picks child topics and then leaf records for a
  natural-language description. Runtime stdlib-only; tests offline. Docs in
  `module_tools/README.md`.
- `module_web/` — implemented: local web dashboard (`app.py`, stdlib HTTP server
  + static HTML/CSS/JS) with three tabs: `module_searcher` control, PDF cleanup
  + journal creation (`module_pdf2md` → `module_database_maker`), and knowledge
  DB operations + analytics/charts/tree/search. Runtime stdlib-only; docs in
  `module_web/README.md`.
- `module_bench/` — implemented: 75-task benchmark for comparing clean model,
  classic RAG (BM25 or embeddings over `cleaned.md`, hybrid mode) and knowledge DB
  (`search_knowledge`), with agentic tool loop, LLM judge and reports. Entrypoint
  `bench.py`; dataset `data/tasks.jsonl`; docs in `module_bench/README.md`.
- `module_learning/` — stub (only `source/__init__.py` + empty `requirements.txt`).

Never commit `*.pdf`, `*.gguf`, `.venv/`, `.docling-cache/`, or generated
`converted.md`/`converted.txt` (see `.gitignore`).

## module_pdf2md

Run everything from inside `module_pdf2md/` (default input folder is `docs/`,
relative to cwd):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e .                # editable; package lives under source/
.\docconvert.cmd --version      # wrapper: uses module .venv, else system python
.\docconvert.cmd docs --pages 1-30 -o sample.md   # quick single-PDF check
```

- **Layout gotcha:** the module README's "Структура проекта" tree wrongly shows
  `docs_convertor/src/`. The real package is `source/docconvert/`
  (`pyproject.toml` uses `packages.find where = ["source"]`). Trust the config.
- Entrypoint `docconvert = docconvert.cli:main`; `_parse_pages` handles `1-20`
  or `5`.
- Cleaning is **two-stage**: `clean_document()` mutates the `DoclingDocument`
  (furniture/TOC/repeated edge lines, uses bbox coords), then `clean_text()`
  post-processes the exported markdown/text. `cli.py` orchestrates and assembles
  the single output.
- Math: formula recognition (`do_formula_enrichment`, `CodeFormulaV2`) is **on by
  default** (`--no-formulas` disables) and is the main runtime cost; it exports
  display formulas as `$$…$$` LaTeX. `cleanup.py` also has `_repair_symbols()`
  (U+FFFD glyphs → `≠`/`′`/`□`, `Ð`/`Ç`/`È` mojibake, HTML entities) and
  `_sanitize_formulas()` (strips decoder loops, `\intertext`, transliterated
  Cyrillic from formula blocks), toggleable via `--no-fix-symbols` /
  `--no-sanitize-formulas`. These are text-level (`clean_text`), not cache-keyed.
- `--cache-dir` JSON cache is keyed on file size + mtime + full contents +
  `repr(options)`, so changing any convert option invalidates it (useful when
  iterating on cleanup without re-running docling).
- Defaults/behavior: md output inserts `# <stem>` + `<!-- source: ... -->` per
  doc and `\n\n---\n\n` separators; `--split` writes per-doc files next to `-o`.
  The combined output is streamed to a temp file next to `-o` and atomically
  replaced at the end; `converter.release_memory()` runs per PDF (gc +
  `torch.cuda.empty_cache()`). Dashboard jobs are serialized (one active job,
  HTTP 409 on concurrent start) to avoid multi-process GPU/RAM OOM.
- Exit codes: `2` = no documents found, `1` = nothing converted. A failure on one
  document logs and continues (`cli.py:239`); use `-v` for tracebacks.
- EasyOCR is an optional extra (`pip install -e ".[easyocr]"`); GPU needs a CUDA
  torch wheel, else `--device cuda` warns and falls back to CPU.

## module_searcher

Requires a running llama.cpp server with an OpenAI-compatible API:
`llama-server -m model.gguf --port 8080` (defaults to `http://127.0.0.1:8080`,
model id is read from `GET /v1/models`). `themes.txt` is currently empty, so a
run does nothing until it is filled (one topic per line). See root `README.md`
for the full flag table.

## module_database_maker

Run from inside `module_database_maker/`; the package is plain `source/` (not
installed — `tests/conftest.py` adds the module root to `sys.path`).

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # runtime is stdlib-only; pytest for tests
python run.py --dry-run --input data/input
python run.py --input data/input --limit 3   # needs llama-server on :8080
python review.py --per-label 2  # manual quality sample, no model calls
python kb.py --help              # semantic tree in SQLite: build/add/merge + read commands
python kb.py build --journal data/journal.jsonl --db data/knowledge.db   # needs llama-server
python kb.py outline --db data/knowledge.db --depth 2                    # no model calls
```

- `CONTRACT.md` is the frozen spec; `source/schema.py` is the shared vocabulary
  (`LABELS`, `Block`, `Record`, `Position`). Treat both as read-only.
- Generated data lives in `data/` (`blocks.json`, `journal.jsonl`,
  `journal.json`, `state.json`, `logs/`, `backup_<ts>/` on `--force`) and is
  gitignored. The default input `data/input/` is not created automatically.
- Exit codes: `0` ok, `1` at least one block failed after retries, `2` missing
  model/input or a refused run (existing journal without `--resume`/`--force`),
  `130` Ctrl+C.
- `--resume` requires matching `model`, `prompt_version`, `input_sha256`,
  `blocks_sha256` and the sizing/grounding options; `--force` backs up
  `journal.jsonl`/`state.json` and restarts.
- Tests: `pip install -r requirements-dev.txt`, then `python -m pytest -q`
  (no network, no model server).

## module_tools

Run from inside `module_tools/`; plain `source/` package
(`tests/conftest.py` adds the module root to `sys.path`), runtime stdlib-only.

```powershell
pip install -r requirements-dev.txt   # pytest for tests
python search.py --db ..\module_database_maker\data\knowledge.db "как умножить две матрицы"
python search.py --limit 5 --trace "правила де Моргана"   # needs llama-server on :8080
python search.py --json "определение обратного отображения"
python mcp_server.py --db ..\module_database_maker\data\knowledge.db   # MCP stdio server
```

- Recursive LLM search: at each node the model picks child topics (`C1…`)
  given the query description; at nodes with records it picks records
  (`R1…`). Read-only against `knowledge.db`; no writes.
- `--db` defaults to `../module_database_maker/data/knowledge.db`. Budgets:
  `--limit`, `--max-children`, `--max-nodes`, `--max-llm-calls`, `--max-depth`.
  `--trace` prints the decisions, `--json` emits hits + trace.
- Python API: `source.tools.search_knowledge(db_path, query, llm, config=SearchConfig(...))`;
  `source.tools.LLM` is the llama.cpp client (same protocol as the other modules).
- MCP server (`mcp_server.py`, `source/tools/mcp.py`): stdio JSON-RPC 2.0,
  one tool `search_knowledge`; methods `initialize`, `ping`, `tools/list`,
  `tools/call`, `logging/setLevel`; stdout is protocol-only, logs go to stderr;
  the model is resolved lazily on the first tool call. Client config example is
  in `module_tools/README.md`.
- Tests: `python -m pytest -q` (offline; fake LLM and temp DBs).

## module_bench

Run from inside `module_bench/`; plain `source/` package (`tests/conftest.py`
adds the module root to `sys.path`), runtime stdlib-only.

```powershell
pip install -r requirements-dev.txt
python bench.py validate
python bench.py stats
python bench.py pipeline --dry-run --limit 3 --out-dir runs\smoke   # no model server
python bench.py run --configs clean rag db --out-dir runs\eval_001   # needs llama-server
python bench.py judge --run-dir runs\eval_001 --judge-model <model>
python bench.py report --run-dir runs\eval_001
```

- `data/tasks.jsonl` (75 tasks, 37 calculation / 15 theory / 11 algorithm /
  12 verification; 17 medium / 58 hard (no easy); docs 0002=30, 0004=15,
  0005=30) is tracked via a `.gitignore` exception; generated `runs/` ignored.
- Tools: `retrieve_chunks` for `rag` — `--rag-mode auto|bm25|embeddings|hybrid`
  over `cleaned.md`; embeddings via `--embeddings-url`, `--embedding-model`,
  `--embeddings-api-key-env` (Polza `/v1/embeddings`, e.g.
  `qwen/qwen3-embedding-4b`), batch/cache `--embedding-cache`
  (`module_bench/cache/` ignored, auto + stdlib); `search_knowledge` from
  `module_tools` for `db`; shared 6000-char tool-context budget
  `--max-context-chars`.
- `--dry-run` uses `DryRunModel`/`DryRunJudge` stubs and FTS5 simulation for DB
  (no network/model calls); real evaluation is LLM-judge only. Judge can use an
  external OpenAI-compatible API via `--judge-url`, `--judge-model`,
  `--judge-api-key-env` (never commit keys), `--judge-json-mode`; default
  agent `--max-tokens` 16384, judge 16384.
- RAG/DB require at least one real tool call per task (harness nudges up to 2
  times, `tool_nudges`; `--allow-tool-skip` disables); the last step / tool
  budget exhaustion forces a final answer. Real run outputs (ignored):
  `module_bench/runs/real_smoke_b040_b066_v3/`,
  `module_bench/runs/hard_B047_judge_deepseek_v2/`.
- RAG on embeddings smoke artifacts (ignored):
  `module_bench/runs/rag_embeddings_smoke/`.
- Qwen3.5-4B full run (workers=4, BM25 RAG, judge DeepSeek; ignored):
  `module_bench/runs/full75_qwen35_4b_deepseek_16k_w4/`, report in
  `module_bench/REPORT_QWEN35_4B.md`.
- Progress: `run`/`judge`/`pipeline` print per-item percentage lines (config and
  overall, elapsed/ETA) and atomically update `<out-dir>/progress.json`
  (`source/bench/progress.py`).
- Parallelism: `--workers N` (default 1) runs tasks/judgments in a thread pool
  (llama.cpp server slots, result order preserved).
- Tests: `python -m pytest -q` (58 offline tests).

## module_web

Plain `source/web/` package (`tests/conftest.py` adds the module root to
`sys.path`); runtime stdlib-only (`http.server`, `sqlite3`, `subprocess`).

```powershell
python module_web\app.py                  # http://127.0.0.1:8765/
python module_web\app.py --port 8765 --open
module_database_maker\.venv\Scripts\python.exe -m pytest -q   # from module_web/
```

- `app.py` + `source/web/server.py`: ThreadingHTTPServer serving `static/` and
  JSON API. Subprocesses use each target module's `.venv` Python when present.
- Unified workspace (`source/web/workspace.py`): `workspace/pdfs` (searcher
  downloads), `workspace/cleaned/cleaned.md` (docconvert), `workspace/journals/
  <journal_id>/` (one folder per journal, never overwritten),
  `workspace/databases/*.db`, `workspace/cache/docling`,
  `workspace/logs/searcher`. Override root via `IP_WORKSPACE_DIR` (tests).
- Tabs: (1) `module_searcher` themes/settings/presets/run/log/inventory;
  (2) fixed-path `docconvert` settings + new-journal settings, actions cleanup /
  journal / chained both, journals list + details; (3) DB selector, `kb.py`
  operations (`build`/`add`/`merge`/`check`) with journal selects populated from
  workspace journals, read-only analytics (SVG/HTML charts, treemap, interactive
  tree, node/record viewers, FTS5 search).
- `source/web/jobs.py`: background job manager, chained steps, log tail, cancel,
  persisted metadata/logs under `module_web/data/jobs/` (gitignored); only one
  job may be active at a time (`JobConflictError` → HTTP 409), and the UI
  disables run buttons while a job is active. `source/web/analytics.py` opens
  SQLite read-only (`mode=ro`); never writes.
- `source/web/{searcher,pipeline,kbops}.py`: settings schemas, validation and
  CLI builders; `presets.py`: named presets in `module_web/data/presets.json`.
- Frontend: `static/js/{api,charts,forms,jobs,tab-searcher,tab-journal,tab-db,app}.js`,
  no CDN; light/dark theme. Tests: `python -m pytest -q` (36 offline tests,
  including HTTP API and an end-to-end dry-run journal job).
