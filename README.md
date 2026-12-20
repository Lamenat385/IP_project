# IP_project

Набор независимых Python-модулей, образующих конвейер для работы с корпусом
PDF-документов (учебники, научные работы):

1. **поиск и загрузка** нужных PDF из интернета (`module_searcher`);
2. **преобразование** PDF в очищенный текст/markdown (`module_pdf2md`);
3. дальнейшая обработка — база знаний, обучение, веб-интерфейс, замеры
   (модули-заготовки, см. ниже).

Каждый модуль изолирован: у него собственный `requirements.txt`, своя папка
`source/` и (локально) своё виртуальное окружение `.venv/`. Виртуальные
окружения и крупные файлы моделей (`*.gguf`) в git не хранятся.

Лицензия: MIT (см. `LICENSE`).

---

## Структура репозитория

```
IP_project/
├── LICENSE
├── README.md
├── .gitignore
├── docs/                       # пустой плейсхолдер docs/pass (папка в git)
├── doab_pdfs/                  # локальная папка для книг открытого доступа (пусто, *.pdf игнорируются)
│
├── module_searcher/            # РЕАЛИЗОВАН: поиск + отбор + скачивание PDF
│   ├── run.py                  # точка входа
│   ├── requirements.txt
│   ├── themes.txt              # список тем (по строке на тему), сейчас пуст
│   ├── source/
│   │   ├── config.py           # Config + parse_args (все параметры CLI)
│   │   ├── pipeline.py         # оркестрация: темы → батчи → отбор → загрузка → проверка
│   │   ├── search.py           # поиск через DuckDuckGo (ddgs), фильтр *.pdf
│   │   ├── relevance.py        # отбор релевантных через llama.cpp сервер (HTTP)
│   │   ├── downloader.py       # скачивание с проверкой %PDF-магии и лимитом размера
│   │   ├── scan_detect.py      # определение сканов через PyMuPDF
│   │   └── logging_setup.py    # текстовый лог + события в JSONL
│   ├── downloads/              # скачанные PDF (локально, *.pdf игнорируются)
│   └── logs/                   # run_*.log и events_*.jsonl
│
├── module_pdf2md/              # РЕАЛИЗОВАН: PDF → один очищенный текст (docconvert)
│   ├── docconvert.cmd          # обёртка запуска для Windows
│   ├── pyproject.toml          # пакет docconvert, console_script docconvert
│   ├── requirements.txt
│   ├── README.md               # подробная документация модуля
│   ├── docs/                   # исходные PDF по умолчанию
│   └── source/docconvert/
│       ├── cli.py              # разбор аргументов и сборка итогового файла
│       ├── converter.py        # обёртка над docling (OCR, GPU, кэш)
│       ├── cleanup.py          # правила очистки документа и текста
│       └── __main__.py         # python -m docconvert
│
├── module_learning/            # ЗАГОТОВКА (только source/__init__.py)
│   ├── requirements.txt        # пуст
│   └── source/__init__.py
│
├── module_database_maker/      # РЕАЛИЗОВАН: текст → журнал (JSONL) → семантическое дерево (SQLite)
│   ├── run.py                  # точка входа: блоки → окно → модель → журнал
│   ├── review.py               # ручная выборка записей по меткам (TASK 53)
│   ├── kb.py                   # точка входа: дерево знаний (build/add/merge + чтение)
│   ├── CONTRACT.md             # зафиксированная спецификация журнала
│   ├── KB.md                   # описание семантического дерева и CLI kb.py
│   ├── KB_CONTRACT.md          # спецификация дерева (схема, API, алгоритмы)
│   ├── requirements.txt        # рантайм — только stdlib
│   └── source/                 # config, blocks, prompts, model, validation, journal, pipeline, kb/
├── module_tools/               # РЕАЛИЗОВАН: рекурсивный LLM-поиск по дереву знаний
│   ├── search.py               # точка входа CLI: описание запроса → релевантные записи
│   ├── mcp_server.py           # MCP-сервер (stdio JSON-RPC 2.0), инструмент search_knowledge
│   ├── README.md               # алгоритм, флаги, MCP, Python API
│   ├── requirements.txt        # рантайм — только stdlib
│   ├── requirements-dev.txt    # pytest
│   └── source/tools/           # db, llm, prompts, search, mcp, cli
├── module_web/                 # РЕАЛИЗОВАН: веб-дашборд (3 вкладки, stdlib runtime)
│   ├── app.py                  # HTTP-сервер: python module_web/app.py [--port 8765 --open]
│   ├── README.md               # вкладки, API, задания, тесты
│   ├── requirements.txt        # рантайм — только stdlib
│   ├── requirements-dev.txt    # pytest
│   ├── source/web/             # paths, validation, searcher, pipeline, kbops, analytics, jobs, presets, server
│   ├── static/                 # index.html, styles.css, js/ (api, charts, forms, jobs, tab-*, app)
│   └── tests/                  # офлайн-тесты (pytest)
├── module_bench/               # РЕАЛИЗОВАН: бенчмарк 75 заданий (clean vs RAG vs БД)
│   ├── bench.py                # CLI: validate/stats/run/judge/report/pipeline
│   ├── README.md               # датасет, конфигурации, LLM-судья, CLI, dry-run
│   ├── requirements.txt        # рантайм — только stdlib
│   ├── requirements-dev.txt    # pytest
│   ├── data/tasks.jsonl        # 75 заданий (JSONL)
│   ├── source/bench/           # schema, retrieval, db_tool, budget, client, runner, judge, report, cli
│   └── tests/                  # 56 офлайн-тестов (фейковые модели, эмбеддинги, временные БД)
└── module_learning/            # ЗАГОТОВКА (только source/__init__.py, requirements пуст)
```

В git отслеживаются только исходники и конфиги: `*.pdf`, `*.gguf`, `.venv/`,
`__pycache__/`, кэш docling и сгенерированные `converted.md/.txt` игнорируются
(см. `.gitignore`).

---

## module_searcher — поиск и загрузка PDF

Конвейер: для каждой темы из `themes.txt` выполняет поиск DuckDuckGo по запросу
`<тема> filetype:pdf`, отбирает релевантные документы локальной LLM через
llama.cpp сервер, скачивает их и проверяет на «сканы» (изображения без
текстового слоя), удаляя сканы из папки загрузок.

Поток данных (`source/pipeline.py`):

```
themes.txt
   │  load_themes()
   ▼
для каждой темы:
   ├─ search.collect_batch()     DDGS-поиск, батчи, дедупликация URL, пагинация
   ├─ для каждого кандидата:
   │     relevance.check()       llama.cpp сервер → YES/NO
   │     downloader.download()   потоковая загрузка, проверка %PDF, лимит размера
   └─ batch_delay                случайная пауза между батчами
   │
verify_downloads()
   └─ scan_detect.analyze_pdf()  скан? → удалить (или оставить при --keep-scans)
```

События пишутся в `logs/events_<run_id>.jsonl`, подробный лог — в
`logs/run_<run_id>.log`. Итоговая статистика (`RunSummary`) выводится в конце.

### Ключевые параметры

| Группа | Параметр | По умолчанию | Назначение |
|---|---|---|---|
| Файлы | `--themes-file` | `themes.txt` | список тем, по строке на тему (`#` — комментарий) |
| | `--download-dir` | `downloads/` | куда складывать PDF |
| | `--log-dir` | `logs/` | логи и события |
| Модель | `--model` | из `/v1/models` | id модели; пусто — взять ту, что загружена в llama.cpp сервере |
| | `--llm-url` | `http://127.0.0.1:8080` | адрес llama.cpp сервера |
| Поиск | `--region` | `ru-ru` | регион DuckDuckGo |
| | `--safesearch` | `moderate` | `on` / `moderate` / `off` |
| | `--batch-min` / `--batch-max` | 15 / 35 | размер батча кандидатов |
| | `--batch-delay-min` / `--batch-delay-max` | 3 / 5 | пауза между батчами, с |
| | `--max-batches-per-theme` | 20 | лимит батчей на тему |
| | `--max-results-per-theme` | 90 | лимит кандидатов на тему |
| | `--max-search-pages` | 8 | страниц выдачи за один батч |
| | `--search-timeout` | 10 | таймаут поиска, с |
| Загрузка | `--request-timeout` | 40 | таймаут запроса, с |
| | `--download-retries` | 3 | число попыток |
| | `--max-file-mb` | 120 | максимальный размер файла, МБ |
| | `--download-delay-min` / `--download-delay-max` | 0 / 0 | пауза между загрузками, с |
| Отбор | `--relevance-retries` | 2 | попытки запроса к модели |
| | `--relevance-timeout` | 120 | таймаут ответа модели, с |
| | `--model-error-relevant` | `false` | считать релевантным при ошибке модели |
| Сканы | `--scan-sample-pages` | 5 | сколько страниц проверять |
| | `--scan-min-text-per-page` | 80 | порог символов на страницу |
| | `--scan-min-image-coverage` | 0.55 | порог покрытия изображением |
| | `--keep-scans` | `false` | не удалять сканы |
| Прочее | `--dry-run` | `false` | только отбор, без загрузки |
| | `--log-level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| | `--seed` | — | фиксировать ГПСЧ (батчи, паузы) |

Булевы флаги поддерживают форму `--flag` / `--no-flag` (`BooleanOptionalAction`).

### Запуск

```powershell
cd module_searcher
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# запустить llama.cpp сервер с OpenAI-совместимым API (модель любая, одна на сервер)
llama-server -m model.gguf --port 8080

# заполнить themes.txt темами (по строке) и запустить
python run.py
```

Зависимости: `ddgs`, `requests`, `PyMuPDF`.

Проверка сканов основана на: числе извлекаемых символов на страницу и доле
площади страницы, занятой изображениями (через `pymupdf`). Если текстового слоя
почти нет, а изображений много — файл считается сканом и удаляется.

---

## module_pdf2md — PDF → очищенный текст (docconvert)

CLI-утилита на базе [docling](https://github.com/docling-project/docling):
преобразует PDF-учебники и статьи в **один очищенный `.md`/`.txt`**, поддерживает
OCR сканированных книг, работу на GPU (CUDA), JSON-кэш конвертаций и гибкую
очистку (колонтитулы, номера страниц, переносы, оглавление, список литературы).

```powershell
cd module_pdf2md
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .

# все PDF из docs/ → converted.md
.\docconvert.cmd
```

Полное описание — в [`module_pdf2md/README.md`](module_pdf2md/README.md)
(установка, все флаги CLI, OCR, GPU, кэширование, правила очистки).

---

## module_database_maker — журнал атомарных записей и дерево знаний

Превращает папку с текстом учебников (`.md`/`.txt` от `module_pdf2md`) в
`journal.jsonl` — машиночитаемый журнал атомарных записей с метками
`факт` / `закон` / `умение` (числовое знание — тоже `факт`). Блоки
нарезаются примерно по 1000 токенов, локальная LLM на llama.cpp сервере
получает окно из пяти блоков и извлекает знания только из центрального; ответ
валидируется и при необходимости починяется один раз.

```powershell
cd module_database_maker
pip install -r requirements.txt
# нужен запущенный llama.cpp сервер с OpenAI-совместимым API на 127.0.0.1:8080
llama-server -m model.gguf --port 8080
python run.py --input data/input
```

Поверх журнала этот же модуль строит семантическое дерево знаний в SQLite:
`kb.py build` создаёт БД из журнала, `kb.py add`/`merge` дополняют и сливают
БД, `outline`/`show`/`find`/`record` читают дерево для агента (без модели).

```powershell
python kb.py build --journal data\journal.jsonl --db data\knowledge.db
python kb.py outline --db data\knowledge.db --depth 2
```

Подробности (все флаги, форматы `data/`, resume/force, `review.py`, дерево
знаний) — в [`module_database_maker/README.md`](module_database_maker/README.md),
[`KB.md`](module_database_maker/KB.md) и
[`KB_CONTRACT.md`](module_database_maker/KB_CONTRACT.md).

---

## module_tools — рекурсивный LLM-поиск по дереву знаний

Принимает словесное описание искомого и рекурсивно обходит семантическое
дерево: на каждом узле LLM выбирает подходящие подтемы среди кандидатов, а в
узлах с записями — релевантные записи. Результат — пачка записей с меткой,
сводкой, полным текстом и путём от корня; есть `--trace` (ход поиска) и
`--json`.

```powershell
cd module_tools
pip install -r requirements-dev.txt   # pytest; runtime — только stdlib
python search.py --db ..\module_database_maker\data\knowledge.db "как умножить две матрицы"
python search.py --limit 5 --trace "правила де Моргана"
```

Тот же инструмент доступен как **MCP-сервер** (`mcp_server.py`, транспорт
stdio, инструмент `search_knowledge`): `python mcp_server.py --db
..\module_database_maker\data\knowledge.db`; пример конфигурации MCP-клиента —
в README модуля.

Нужен запущенный llama.cpp сервер (как для `module_database_maker`) и
`knowledge.db`. Алгоритм, флаги, MCP и Python API (`search_knowledge`) — в
[`module_tools/README.md`](module_tools/README.md).

---

## module_web — веб-дашборд

Локальный дашборд с тремя вкладками:

1. **Поиск PDF** — управление `module_searcher`: темы, основные/дополнительные
   настройки с пресетами, проверка модели, запуск/остановка с живым логом;
   PDF скачиваются в `workspace/pdfs`;
2. **Очистка и журнал** — `module_pdf2md` и `module_database_maker/run.py` без
   выбора файлов: все PDF из `workspace/pdfs` очищаются в
   `workspace/cleaned/cleaned.md`, затем создаётся **новый журнал** в
   `workspace/journals/<id>/` (старые журналы не перезаписываются); видны
   список журналов и подробности;
3. **База знаний** — операции `kb.py` (`build` / `add` / `merge` / `check`) с
   выбором используемого журнала из списка, аналитика дерева (KPI, графики,
   treemap, интерактивное дерево, карточки записей, дубли, аномалии) и
   FTS5-поиск.

```powershell
python module_web\app.py                 # http://127.0.0.1:8765/
python module_web\app.py --port 8765 --open
```

Runtime — только stdlib (плюс собственный SVG/HTML-фронтенд без CDN); команды
модулей запускаются через их `.venv`. Аналитика и поиск по БД работают без
модели; запуск поиска/очистки/журнала/LLM-операций требует llama.cpp (для
`docconvert` — docling в `module_pdf2md/.venv`). Подробности, API и тесты — в
[`module_web/README.md`](module_web/README.md).

---

## module_bench — бенчмарк: clean / классический RAG / семантическая БД

Модуль содержит **75 заданий** по содержанию документов, использованных для
создания БД (пособия `0002`/`0004`/`0005`), и каркас для сравнения трёх
конфигураций агента:

- `clean` — модель отвечает только по условию задания;
- `rag` — агент с инструментом `retrieve_chunks`: BM25, dense-поиск по
  эмбеддингам или гибрид BM25 + эмбеддинги по чанкам `cleaned.md`;
- `db` — агент с инструментом `search_knowledge` (рекурсивный LLM-поиск по
  дереву `knowledge.db` из `module_tools`).

RAG и DB получают единый бюджет контекста (6000 символов). Ответы оценивает
только LLM-судья (старшая модель) по эталонной сводке: правильность,
отсутствие галлюцинаций, логическая безупречность. Реальные прогоны требуют
llama.cpp сервер; без него доступен полный dry-run на заглушках.

```powershell
cd module_bench
pip install -r requirements-dev.txt
python bench.py validate
python bench.py stats
python bench.py pipeline --dry-run --limit 3   # проверка конвейера без модели
python -m pytest -q                             # 56 офлайн-тестов
```

Подробности (состав датасета, поля заданий, CLI, судья, артефакты, dry-run) —
в [`module_bench/README.md`](module_bench/README.md).

---

## Модули-заготовки

Следующий модуль сейчас содержит только пустой пакет `source/__init__.py` и
пустой `requirements.txt` — реализация ещё не начата:

- `module_learning/` — обучение/работа с моделью.

---

## Лицензия

MIT. См. файл [`LICENSE`](LICENSE).
