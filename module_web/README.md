# module_web — веб-дашборд IP_project

Локальный дашборд с тремя вкладками, работающий в **едином файловом
пространстве** `workspace/`: пользователь не выбирает файлы и пути — нажимает
кнопки, а результаты складываются в общие папки.

```
workspace/
  pdfs/                      скачанные PDF (module_searcher)
  cleaned/cleaned.md         очищенный текст всех PDF (module_pdf2md)
  journals/<journal_id>/     журналы: journal.jsonl, blocks.json, state.json, logs/
  databases/                 БД знаний SQLite (knowledge.db, combined.db)
  cache/docling/             кэш docling
  logs/searcher/             логи/события запусков поиска
```

Каждый запуск формирования журнала создаёт **новый журнал** в отдельной папке
`workspace/journals/journal_YYYYMMDD_HHMMSS/` — предыдущие журналы не
перезаписываются. На вкладке «База знаний» можно выбрать, какой журнал
использовать для сборки/добавления в БД.

Путь `workspace` по умолчанию — `<repo>/workspace`; его можно переопределить
переменной окружения `IP_WORKSPACE_DIR` (используется тестами).

## Запуск

```powershell
python module_web\app.py
# или
module_web\.venv\Scripts\python.exe module_web\app.py --port 8765 --open
```

Откройте `http://127.0.0.1:8765/`. Флаги: `--host` (127.0.0.1), `--port`
(8765), `--data-dir` (состояние дашборда: пресеты и логи заданий,
`module_web/data`), `--llm-url`, `--open`, `--verbose`.

Runtime — только стандартная библиотека Python; frontend — статические
HTML/CSS/JS без CDN и внешних библиотек (графики — собственный SVG/HTML).
Команды модулей запускаются через Python из `.venv` соответствующего модуля
(`module_searcher`, `module_pdf2md`, `module_database_maker`), иначе текущий.

**Что нужно:** llama.cpp с OpenAI-совместимым API (`http://127.0.0.1:8080`)
для поиска, журнала и LLM-операций БД; docling/torch в `module_pdf2md/.venv`
для очистки; аналитика и поиск по БД работают без модели (только чтение).

## Вкладка 1 — Поиск PDF (`module_searcher`)

- Редактор **тем поиска** (чипы, добавление, вставка списком; общий файл
  `module_searcher/themes.txt`), сохранение автоматическое.
- **Основные настройки** (LLM URL/модель, лимиты на тему, dry-run) и
  свёрнутый блок «Дополнительные настройки»; пресеты из выпадающего списка +
  сохранение своих пресетов (`module_web/data/presets.json`).
- Кнопка «Запустить поиск» скачивает PDF в **`workspace/pdfs`**; статус модели,
  живой лог, отмена, история заданий.
- Инвентарь `workspace/pdfs` по темам и история запусков из
  `workspace/logs/searcher` с деталями.

## Вкладка 2 — Очистка и журнал

Никакого выбора источников/выходных файлов:

1. **Очистка PDF** — все PDF из `workspace/pdfs` конвертируются docling в
   `workspace/cleaned/cleaned.md` (OCR, формулы, очистка; основные настройки на
   виду, остальные — в «Дополнительных настройках»).
2. **Новый журнал** — из `workspace/cleaned/cleaned.md` создаётся новый журнал в
   `workspace/journals/<journal_id>/` (LLM, блоки, grounding; основные
   настройки — LLM, остальные свёрнуты).

Кнопки:

- **«Очистить и сформировать новый журнал»** — шаг 1, затем шаг 2 подряд;
- **«Только очистить PDF»** — обновить `cleaned.md`;
- **«Только сформировать журнал»** — создать новый журнал из текущего
  `cleaned.md`.

Карточки состояния показывают PDF в workspace, очищенный текст, число журналов
и последний журнал. Таблица **«Журналы в workspace»** перечисляет все журналы
(id, дата, записи, метки, документы, состояние, размер); клик по строке
открывает подробности журнала (метки, документы, `state.json`, `blocks.json`,
последние записи).

## Вкладка 3 — База знаний

### Панель и аналитика

Селектор существующих БД из `workspace/databases`, проверка инвариантов,
вкладки «Аналитика» / «Операции с БД» / «Поиск и просмотр». Аналитика: KPI,
кольцевая диаграмма меток, stacked-бары и treemap тем, распределение по
уровням дерева, гистограмма размеров листьев, баланс/концентрация (HHI),
таблицы тем/журналов/документов, интерактивное дерево с деталями узлов и
карточками записей, дубли, аномалии и FTS5-поиск.

### Операции с БД

Выбор **журнала** для каждой операции — из списка журналов workspace:

- **build · новая БД** — выбранный журнал собирается в
  `workspace/databases/knowledge.db` (есть `--overwrite`);
- **add · добавить журнал** — выбрать существующую БД и журнал из списков;
- **merge · слить две БД** — выбрать две БД из списков; результат в
  `workspace/databases/combined.db` (есть `--overwrite`).

Пути не вводятся вручную; селекторы журналов/БД обновляются при открытии
подвкладки и после завершения задания. Общие параметры LLM/дерева — с
пресетами, лишние параметры в «Дополнительных настройках».

## Задания

- Одновременно выполняется **одно задание**: пока оно активно, кнопки запуска
  показывают «⏳ Выполняется…» и заблокированы, история заданий заблокирована;
  повторный запрос с другой вкладки получает HTTP 409. Это защищает от
  случайного параллельного запуска тяжёлых `docconvert`/LLM-процессов.
- Пока заданий нет, консоль показывает одну строку-подсказку; полный лог
  появляется после запуска. Логи/метаданные — `module_web/data/jobs/`; при
  старте сервера незавершённые задания помечаются `interrupted`.
- Отмена на Windows — `taskkill /T /F`, на POSIX — `SIGTERM` группе процесса.

## Устройство модуля

```
module_web/
├── app.py                     # HTTP-сервер, argparse, Ctrl+C
├── README.md
├── requirements.txt           # runtime: только stdlib
├── requirements-dev.txt       # pytest
├── source/web/
│   ├── paths.py               # пути модулей, выбор python из venv, file_info
│   ├── workspace.py           # единое workspace/: pdfs, cleaned, journals, databases
│   ├── validation.py          # приведение/проверка типов настроек (HTTP 400)
│   ├── searcher.py            # настройки/команда searcher, темы, overview, probe_llm
│   ├── pipeline.py            # настройки/команды docconvert и run.py, overview
│   ├── kbops.py               # команды kb.py build/add/merge, инвентарь БД/журналов
│   ├── analytics.py           # read-only SQLite аналитика, check, FTS, узлы/записи
│   ├── jobs.py                # фоновые задания, цепочки, лог, отмена, сериализация
│   ├── presets.py             # именованные пресеты (JSON)
│   └── server.py              # ThreadingHTTPServer, маршруты API, статика
├── static/
│   ├── index.html, styles.css
│   └── js/{api,charts,forms,jobs,tab-searcher,tab-journal,tab-db,app}.js
└── tests/                     # офлайн-тесты pytest (40)
```

## HTTP API (кратко)

| Метод и путь | Назначение |
|---|---|
| `GET /api/status` | статус приложения, модулей и llama.cpp (`?llm_url=`) |
| `GET /api/workspace` | состояние workspace: PDF, cleaned.md, список журналов |
| `GET /api/searcher/schema`, `/api/cleanup/schema`, `/api/journal/schema`, `/api/kb/schema` | схемы настроек |
| `GET/PUT /api/searcher/themes` | чтение/сохранение тем |
| `GET /api/searcher/overview`, `/api/searcher/runs/<run_id>` | инвентарь PDF, история, детали |
| `POST /api/searcher/run` | запуск поиска (скачивание в `workspace/pdfs`) |
| `GET /api/journal/overview?journal=<id>` | подробности журнала |
| `POST /api/pipeline/run` | `{mode: "cleanup"|"journal"|"both", cleanup?, journal?}`; новый журнал создаётся автоматически |
| `GET /api/kb/databases` | БД и журналы workspace + пути по умолчанию |
| `GET /api/kb/analytics`, `/api/kb/check`, `/api/kb/search`, `/api/kb/node`, `/api/kb/record` | аналитика, проверка, поиск, просмотр |
| `POST /api/kb/run` | `{operation: "build"|"add"|"merge", params}`; `journals` — id журналов или пути |
| `GET /api/jobs`, `/api/jobs/<id>`, `POST /api/jobs/<id>/cancel` | задания, лог, отмена |
| `GET/POST/DELETE /api/presets` | пресеты (scope searcher/cleanup/journal/kb) |

Изменения в `knowledge.db` дашборд не делает — только `kb.py` в фоновом
задании; аналитика открывает SQLite в режиме `mode=ro`.

## Тесты

```powershell
cd module_web
python -m pytest -q
# в репозитории также:
module_database_maker\.venv\Scripts\python.exe -m pytest -q
```

Тесты офлайн и используют временный `IP_WORKSPACE_DIR`; покрывают схемы,
команды модулей, аналитику, FTS, задания/отмену/конфликт 409, единый workspace
(фиксированные пути очистки/журнала, выбор журнала для build, создание
нескольких журналов без перезаписи) и сквозной dry-run журнала через API.

## Ограничения

- Сервер рассчитан на локальную работу (`127.0.0.1`), без аутентификации.
- Выбор файлов через браузер не предусмотрен: все данные — в `workspace/`.
- `docconvert` и LLM-операции могут идти долго; прогресс виден по логу.
