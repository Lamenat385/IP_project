# module_tools

Инструменты для работы с деревом знаний, построенным
`module_database_maker/kb.py`. Сейчас реализован один инструмент —
**рекурсивный LLM-поиск по дереву** (`search.py`), доступный также как
**MCP-сервер** (`mcp_server.py`, транспорт stdio).

## Что делает поиск

На вход подаётся словесное описание того, что нужно найти. Алгоритм идёт по
семантическому дереву сверху вниз:

1. На текущем узле модели показывается описание запроса и список подтем-детей
   (id `C1…`, заголовок, сводка, ключевые слова, число записей в поддереве).
   Модель выбирает подтемы, которые стоит посмотреть (не больше
   `--max-children`), либо отвечает, что подходящих нет.
2. Алгоритм рекурсивно заходит в выбранные подтемы в том порядке, в котором
   их вернула модель.
3. Если у узла есть свои записи (обычно это лист), модели показываются
   кандидаты-записи (id `R1…`, метка, сводка, текст) и она выбирает
   релевантные (не больше, чем осталось до `--limit`).
4. Поиск останавливается, когда набрано `--limit` записей или исчерпан бюджет
   (`--max-nodes`, `--max-llm-calls`). Ничего не теряется: если модель не
   выбрала ничего, ветка просто пропускается.

Модель не копирует внутренние id базы и хэши uid: ей даются короткие локальные
id кандидатов (`C1`, `R1`), а обратное сопоставление делает программа. Записи
возвращаются целиком (`text`), вместе с меткой, сводкой и путём от корня.

## Запуск

Нужен файл `module_database_maker/data/knowledge.db` (создаётся
`python kb.py build ...` в `module_database_maker`) и запущенный llama.cpp
сервер с OpenAI-совместимым API, как для `module_database_maker`:

```powershell
cd module_tools
pip install -r requirements-dev.txt   # pytest; runtime-зависимостей нет

# в отдельном терминале
llama-server -m model.gguf --port 8080

# поиск (db по умолчанию — ..\module_database_maker\data\knowledge.db)
python search.py "как умножить две матрицы"
python search.py --limit 5 --trace "как умножить две матрицы"
python search.py --json "правила де Моргана" > result.json
```

Пример реального вывода с `--trace`:

```
Ход поиска:
  темы  узел [1] «Корпус»: кандидатов 17 -> [9] Свойства умножения матриц, [7] Матрицы и матричные операции
  темы  узел [9] «Свойства умножения матриц»: кандидатов 8 -> [79] Определение и условия умножения матриц, [84] Блочные и покомпонентные разложения произведения
  записи узел [79] «Определение и условия умножения матриц»: кандидатов 11 -> 605bef20…, 8c67c484…

Найдено записей: 5 (вызовов LLM: 3, узлов: 3, причина остановки: limit_reached)

[1] 605bef20… (факт) — Определение произведения матриц
    Путь: Корпус > Свойства умножения матриц > Определение и условия умножения матриц
    Текст: Произведением матрицы A размера m×p на матрицу B размера p×n называется …
```

### Флаги

| Флаг | По умолчанию | Смысл |
|---|---|---|
| `--db` | `..\module_database_maker\data\knowledge.db` | файл дерева знаний |
| `--limit` | `10` | сколько записей собрать |
| `--max-children` | `3` | сколько подтем максимум выбирает LLM на одном узле |
| `--max-nodes` | `40` | бюджет посещённых узлов |
| `--max-llm-calls` | `30` | бюджет вызовов LLM |
| `--max-depth` | без ограничения | максимальная глубина узлов (корень = 0) |
| `--record-batch-size` | `25` | сколько записей узла показывать модели за один вызов |
| `--record-text-chars` | `600` | сколько символов текста записи показывать модели |
| `--llm-url` | `http://127.0.0.1:8080` | адрес llama.cpp сервера |
| `--model` | из `/v1/models` | id модели |
| `--timeout` | `120` | таймаут одного запроса, с |
| `--max-tokens` | `1024` | лимит токенов ответа |
| `--temperature` | `0.0` | температура генерации |
| `--trace` | выкл. | показать ход поиска (какие темы и записи выбраны) |
| `--json` | выкл. | вывести результат одним JSON-объектом |

Коды выхода: `0` — поиск выполнен (даже если ничего не найдено), `2` — нет
файла БД / неверные параметры / модель недоступна, `1` — прочие ошибки,
`130` — Ctrl+C.

### JSON-результат

```json
{
  "query": "как умножить две матрицы",
  "hits": [
    {
      "uid": "605bef20deac0fe2e6db1fc0e54c2ea76c9aea12",
      "label": "факт",
      "summary": "Определение произведения матриц",
      "text": "Произведением матрицы A …",
      "node_id": 79,
      "node_title": "Определение и условия умножения матриц",
      "path": [
        {"node_id": 1, "title": "Корпус"},
        {"node_id": 9, "title": "Свойства умножения матриц"},
        {"node_id": 79, "title": "Определение и условия умножения матриц"}
      ]
    }
  ],
  "trace": [
    {"action": "topics", "node_id": 1, "title": "Корпус", "candidates": 17,
     "selected": [{"node_id": 9, "title": "Свойства умножения матриц"}, …]},
    {"action": "records", "node_id": 79, "title": "…", "candidates": 11, "selected": ["605bef20…", …]}
  ],
  "llm_calls": 3,
  "visited_nodes": 3,
  "reason": "limit_reached"
}
```

`reason`: `limit_reached`, `node_budget`, `llm_budget`, `exhausted`, `empty_tree`.

## MCP-сервер (`mcp_server.py`)

Тот же поиск доступен MCP-клиентам (Claude Desktop, Cursor, собственный агент)
по транспорту **stdio**: newline-delimited JSON-RPC 2.0, без сетевого порта и
без сторонних зависимостей. Сервер регистрирует один инструмент
`search_knowledge` с `inputSchema` из `source/tools/mcp.py`.

```powershell
cd module_tools
python mcp_server.py --db ..\module_database_maker\data\knowledge.db
```

Пример конфигурации MCP-клиента:

```json
{
  "mcpServers": {
    "knowledge-tree-search": {
      "command": "C:\\Some_Projects\\IP_project\\module_database_maker\\.venv\\Scripts\\python.exe",
      "args": [
        "C:\\Some_Projects\\IP_project\\module_tools\\mcp_server.py",
        "--db", "C:\\Some_Projects\\IP_project\\module_database_maker\\data\\knowledge.db"
      ]
    }
  }
}
```

Если `python` с пакетом `pytest`/проектом уже в `PATH`, можно указать
`"command": "python"` и путь к `mcp_server.py`. Дополнительные флаги сервера:
`--llm-url`, `--model`, `--timeout`, `--max-tokens`, `--temperature`,
`--log-level` (логи идут в stderr, stdout занят протоколом).

Флаги инструмента `search_knowledge`:

| Аргумент | По умолчанию | Смысл |
|---|---|---|
| `query` (обязателен) | — | словесное описание искомого |
| `limit` | `10` | сколько записей собрать (1–50) |
| `max_children` | `3` | сколько подтем максимум выбирает LLM на узле (1–10) |
| `max_nodes` | `40` | бюджет посещённых узлов (1–200) |
| `max_llm_calls` | `30` | бюджет вызовов LLM (1–100) |
| `max_depth` | без ограничения | максимальная глубина (корень = 0) |
| `record_batch_size` | `25` | записей узла на один вызов модели (1–50) |
| `record_text_chars` | `600` | символов текста записи в промпте (50–2000) |

Ответ инструмента — `{"content": [{"type": "text", "text": "<JSON>"}],
"isError": false}`, где `<JSON>` — тот же объект, что и в `search.py --json`
(`query`, `hits`, `trace`, `llm_calls`, `visited_nodes`, `reason`). При
недоступной модели или отсутствующей БД возвращается `isError: true` с
текстом `error: …`; неверные аргументы/неизвестный инструмент — JSON-RPC
ошибка `-32602`.

Поддерживаемые методы: `initialize`, `notifications/initialized`,
`ping`, `tools/list`, `tools/call`, `logging/setLevel`. Модель не
опрашивается при старте сервера: `initialize`, `tools/list` и `ping` работают
без llama.cpp; вызов `search_knowledge` сам разрешает модель через
`/v1/models`.

## Python API

```python
from source.tools import LLM, SearchConfig, search_knowledge

llm = LLM(base_url="http://127.0.0.1:8080")
llm.ensure_model()
result = search_knowledge(
    "../module_database_maker/data/knowledge.db",
    "как умножить две матрицы",
    llm,
    config=SearchConfig(limit=5, max_children=3, max_nodes=20),
)
for hit in result.hits:
    print(hit.uid, hit.label, hit.summary, hit.text)
```

`search_knowledge` не требует сети самой по себе: `llm` — любой объект с
методом `chat_json(*, system, user, schema, name)`; в тестах используется
фейковая модель.

## Структура

```
module_tools/
├── search.py                  # точка входа CLI
├── mcp_server.py              # MCP-сервер (stdio JSON-RPC 2.0)
├── README.md
├── requirements.txt           # runtime: stdlib only
├── requirements-dev.txt       # pytest
├── source/
│   ├── __init__.py
│   └── tools/
│       ├── __init__.py        # search_knowledge, SearchConfig, LLM, MCPSearchServer, …
│       ├── db.py              # read-only доступ к knowledge.db (узлы, записи, пути)
│       ├── llm.py             # клиент llama.cpp (OpenAI HTTP), JSON-схемы, повторы
│       ├── prompts.py         # промпты выбора подтем/записей и SELECT_SCHEMA
│       ├── search.py          # рекурсивный алгоритм
│       ├── mcp.py             # MCP: initialize/tools/list/tools/call, stdio-транспорт
│       └── cli.py             # argparse, вывод text/JSON/trace
└── tests/                     # офлайн-тесты (фейковая модель, временные БД)
```

## Тесты

Офлайн, без сети и llama.cpp:

```powershell
cd module_tools
pip install -r requirements-dev.txt
python -m pytest -q
```

## Ограничения

- Инструмент только читает `knowledge.db`; запись, перестройка дерева и
  индексов остаются в `module_database_maker`.
- Качество поиска определяется моделью: на слабой модели возможны пропуски
  релевантных веток или лишние записи; `--trace` показывает, где именно модель
  свернула не туда.
- Поиск словесный, по заголовкам/сводкам/ключевым словам узлов и текстам
  записей; эмбеддингов и векторного индекса нет.
- Результат детерминирован при `temperature=0` и фиксированном `seed`.
