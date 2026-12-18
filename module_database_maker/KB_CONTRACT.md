# Контракт подсистемы семантического дерева (`kb.py`) модуля `module_database_maker`

Подсистема строит **семантическое дерево** из атомарных записей журнала
(`data/journal.jsonl` этого же модуля) и хранит его в одном файле SQLite.
Дерево нужно агенту для навигации: узел → подтемы → записи.

Три операции над БД (вариант B — семантическое дерево):

- `build` — новая БД из журнала (или нескольких журналов);
- `add` — добавить записи из другого журнала в существующую БД;
- `merge` — совместить две БД в одну.

Плюс команды чтения для агента: `outline`, `show`, `find`, `record`, `path`,
`stats`, `check`.

Подсистема самодостаточная (stdlib-only runtime: `sqlite3`, `urllib`,
`argparse`), в `module_tools` ничего не подключается. LLM — локальный
llama.cpp сервер с OpenAI-совместимым API (`http://127.0.0.1:8080` по
умолчанию, тот же, что использует журнал).

## 1. Инварианты и идентичность

- Запись журнала: `id`, `label`, `summary`, `text`, `block_id`, `position`
  (`doc`, `heading_path`, `char_start`, `char_end`, `line_start`, `line_end`),
  `run_id`, `prompt_version`, `created_at`. Метки: `факт`, `закон`, `умение`.
- `id` записей уникальны только внутри своего журнала (`E000001` есть в каждом
  журнале), поэтому внутренний uid записи **не зависит от журнала**:

  ```python
  normalize_for_compare(text)   # casefold, ё→е, пунктуация→пробел, схлопнуть пробелы
  record_uid(text, label) = sha1(normalize_for_compare(text) + "\x1f" + label).hexdigest()
  ```

- Один uid = одна каноническая запись в `records`; все её вхождения
  (журнал, `source_id`, документ, блок, смещения) — строки `occurrences`.
  Одинаковый текст с разной меткой = разные записи.
- `node_records.uid UNIQUE`: каждая запись привязана не более чем к одному узлу.
  Записи без узла — `unplaced` (видны в `stats`/`check`, их подбирает `add`).
- Дерево: один корень (`parent_id IS NULL`), у узла есть `title`, `summary`,
  `keywords` (JSON-список строк), `depth`, `path` (`"1/7/23"`), `dirty`.
  Записи могут лежать как в листе, так и во внутреннем узле; узел с числом
  прямых записей > `leaf_cap` (по умолчанию 20) дробим, пока `depth < max_depth`
  (по умолчанию 4).
- Идемпотентность: повторный `add`/`merge` того же журнала (по `sha256` файла)
  не создаёт дублей; одинаковые записи из разных журналов дают один uid и
  несколько `occurrences`.

## 2. Хранилище (SQLite)

`Store.create(path)` создаёт новый файл (если файл существует — `StoreError`).
`Store.open(path, readonly=False)` открывает существующий, проверяет
`schema_version` в `meta`.

```sql
meta(k TEXT PRIMARY KEY, v TEXT NOT NULL)

journals(
  journal_id INTEGER PRIMARY KEY,
  sha256 TEXT NOT NULL UNIQUE,
  path TEXT NOT NULL DEFAULT '',
  imported_at TEXT NOT NULL,
  records_total INTEGER NOT NULL DEFAULT 0,
  records_new INTEGER NOT NULL DEFAULT 0,
  records_dup INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'done'          -- 'importing' | 'done'
)

records(uid TEXT PRIMARY KEY, label TEXT NOT NULL, summary TEXT NOT NULL, text TEXT NOT NULL)

occurrences(
  journal_id INTEGER NOT NULL REFERENCES journals,
  source_id TEXT NOT NULL,
  uid TEXT NOT NULL REFERENCES records,
  block_id TEXT NOT NULL DEFAULT '',
  doc TEXT NOT NULL DEFAULT '',
  heading_path TEXT NOT NULL DEFAULT '[]',      -- JSON-массив строк
  char_start INTEGER NOT NULL DEFAULT 0,
  char_end INTEGER NOT NULL DEFAULT 0,
  line_start INTEGER NOT NULL DEFAULT 0,
  line_end INTEGER NOT NULL DEFAULT 0,
  run_id TEXT NOT NULL DEFAULT '',
  prompt_version TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (journal_id, source_id)
)
CREATE INDEX occurrences_uid ON occurrences(uid);

nodes(
  node_id INTEGER PRIMARY KEY AUTOINCREMENT,
  parent_id INTEGER REFERENCES nodes(node_id) ON DELETE CASCADE,
  title TEXT NOT NULL,
  summary TEXT NOT NULL DEFAULT '',
  keywords TEXT NOT NULL DEFAULT '[]',         -- JSON-массив строк
  depth INTEGER NOT NULL DEFAULT 0,
  path TEXT NOT NULL DEFAULT '',
  dirty INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT ''
)
CREATE INDEX nodes_parent ON nodes(parent_id);
CREATE INDEX nodes_path ON nodes(path);

node_records(
  node_id INTEGER NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
  uid TEXT NOT NULL UNIQUE REFERENCES records(uid),
  PRIMARY KEY (node_id, uid)
)

nodes_fts USING fts5(node_id UNINDEXED, title, summary, keywords,
                     tokenize='unicode61 remove_diacritics 2')
records_fts USING fts5(uid UNINDEXED, summary, text,
                       tokenize='unicode61 remove_diacritics 2')

llm_cache(prompt_hash TEXT PRIMARY KEY, model TEXT NOT NULL DEFAULT '',
          response TEXT NOT NULL, created_at TEXT NOT NULL)
```

FTS-таблицы — обычные (не external content), поддерживаются кодом `Store`
(create/update/delete/rebuild). `meta` хранит: `schema_version=1`,
`created_at`, `kb_prompt_version`, `llm_model`, `leaf_cap`, `max_depth`.

## 3. API по файлам

### `source/kb/schema.py`

```python
LABELS: tuple[str, ...] = ("факт", "закон", "умение")
SCHEMA_VERSION: int = 1
DEFAULT_LEAF_CAP: int = 20
DEFAULT_MAX_DEPTH: int = 4
DEFAULT_BATCH_SIZE: int = 60
DEFAULT_UNIT_CHUNK: int = 25

@dataclass(frozen=True)
class Unit:
    unit_id: str                 # "U000001"
    doc: str
    heading: str
    record_uids: tuple[str, ...]
    samples: tuple[str, ...]     # до 3 сводок для подсказки модели

def normalize_for_compare(text: str) -> str
def record_uid(text: str, label: str) -> str        # sha1; разный label → разный uid
def normalize_title(title: str) -> str              # casefold, ё→е, снять "§ 3.", "Глава 7:", пунктуацию
def title_tokens(text: str) -> set[str]             # слова длиной >= 3 из normalize_title
def title_similarity(a_title: str, a_keywords: Sequence[str],
                     b_title: str, b_keywords: Sequence[str]) -> float   # Jaccard по токенам title+keywords, 0..1
```

### `source/kb/store.py`

```python
class StoreError(RuntimeError): ...

class Store:
    @classmethod
    def create(cls, path: Path | str, *, meta: Mapping[str, str] | None = None) -> "Store"
    @classmethod
    def open(cls, path: Path | str, *, readonly: bool = False) -> "Store"
    def close(self) -> None
    def __enter__(self) -> "Store"
    def __exit__(self, *exc) -> None
    def transaction(self)            # contextmanager: BEGIN IMMEDIATE / COMMIT / ROLLBACK

    # meta
    def get_meta(self, key: str, default: str | None = None) -> str | None
    def set_meta(self, key: str, value: str) -> None
    def set_meta_many(self, values: Mapping[str, str]) -> None

    # journals / records / occurrences
    def journal_by_sha(self, sha256: str) -> dict | None
    def journal(self, journal_id: int) -> dict | None
    def begin_journal(self, sha256: str, path: str) -> int
        # новый журнал или сброс недописанного: удаляет его occurrences, status='importing'
    def finish_journal(self, journal_id: int, *, records_total: int,
                       records_new: int, records_dup: int) -> None
    def discard_journal(self, journal_id: int) -> int
        # откат импорта: удалить occurrences журнала, строку journals и записи
        # без occurrences (вместе с records_fts); вернуть число удалённых записей
    def insert_record_if_new(self, uid: str, label: str, summary: str, text: str) -> bool
    def insert_occurrence(self, journal_id: int, source_id: str, uid: str, *,
                          block_id: str = "", doc: str = "", heading_path: Sequence[str] = (),
                          char_start: int = 0, char_end: int = 0,
                          line_start: int = 0, line_end: int = 0,
                          run_id: str = "", prompt_version: str = "",
                          created_at: str = "") -> bool      # INSERT OR IGNORE; True если вставили
    def record(self, uid: str) -> dict | None
    def occurrences(self, uid: str) -> list[dict]
    def iter_records(self) -> Iterator[dict]               # uid,label,summary,text
    def iter_occurrences(self, journal_id: int | None = None) -> Iterator[dict]
    def unplaced_records(self) -> list[dict]
        # uid,label,summary,text,doc,heading_path(list),journal_id,source_id,block_id;
        # primary occurrence = min(journal_id, source_id); порядок по (journal_id, source_id)

    # nodes
    def create_node(self, *, parent_id: int | None, title: str, summary: str = "",
                    keywords: Sequence[str] = (), dirty: bool = False) -> int
    def get_node(self, node_id: int) -> dict | None
        # node_id,parent_id,title,summary,keywords(list),depth,path,dirty,created_at
    def children(self, node_id: int) -> list[dict]         # ORDER BY node_id
    def update_node(self, node_id: int, *, title: str | None = None,
                    summary: str | None = None, keywords: Sequence[str] | None = None,
                    dirty: bool | None = None) -> None
    def delete_node(self, node_id: int) -> None            # с поддеревом; записи остаются unplaced
    def attach_records(self, node_id: int, uids: Sequence[str]) -> int
        # запись к узлу; если уже в другом узле — переносит; возвращает число привязок
    def node_records(self, node_id: int, *, include_text: bool = False) -> list[dict]
        # uid,label,summary[,text]; порядок привязки (rowid)
    def record_node(self, uid: str) -> dict | None         # узел записи или None
    def path_nodes(self, node_id: int) -> list[dict]       # root..node
    def labels_count(self, node_id: int) -> dict[str, int] # по поддереву: {"факт":..,"закон":..,"умение":..}
    def subtree_count(self, node_id: int) -> dict          # {"total": n, "факт":.., "закон":.., "умение":..}
    def top_nodes(self) -> list[dict]                      # parent_id IS NULL, ORDER BY node_id
    def find_nodes(self, query: str, *, limit: int = 10) -> list[dict]
        # node_id,title,summary,keywords,path,depth,rank (bm25, меньше — лучше)
    def find_records(self, query: str, *, limit: int = 10, label: str | None = None) -> list[dict]
        # uid,label,summary,rank,node_id (узел или None)
    def fts_sync_all(self) -> None

    # cache (llama.cpp ответы)
    def cache_get(self, key: str) -> str | None
    def cache_put(self, key: str, response: str, *, model: str = "") -> None

    # служебное
    def overview(self) -> dict
        # records, occurrences, journals, nodes, leaves, max_depth, unplaced,
        # labels {факт,закон,умение}, root_id, schema_version
    def check(self) -> list[str]                           # список нарушений инвариантов; [] — ок
```

`find_*`: содержимое запроса разбивается на слова (`[0-9A-Za-zА-Яа-яЁё]+`,
длина >= 2), каждое превращается в FTS-токен `"слово"*` (в кавычках, чтобы
слова `AND`/`OR`/`NOT` искались как слова, а не как операторы), соединение
` OR `. Пустой запрос → `[]`. При ошибке синтаксиса FTS — `[]`, прочие ошибки
БД пробрасываются. `nodes_fts` хранит `rowid = node_id`, поэтому
обновление/удаление узла не сканирует всю FTS-таблицу.

`check()` проверяет: меньше/больше одного корня; `path`/`depth` совпадают с
родителем; битые ссылки; записи в несуществующих узлах; записи без
`occurrences` (и не привязанные к узлу) — «призраки» упавшего импорта; FTS-строки
соответствуют таблицам; дубли привязок (по схеме невозможны). Unplaced записи
— не нарушение, а состояние (видны в `overview()["unplaced"]`).

### `source/kb/importer.py`

```python
@dataclass(frozen=True)
class ImportResult:
    journal_id: int
    sha256: str
    path: str
    skipped: bool          # журнал с таким sha уже полностью импортирован
    records_total: int
    records_new: int
    records_dup: int

def file_sha256(path: Path | str) -> str
def import_journal(store: Store, path: Path | str, *, batch_size: int = 500,
                   progress: Callable[[int], None] | None = None) -> ImportResult
```

- Читает JSONL потоково; пустые строки пропускает. Ошибка в строке →
  `ValueError(f"line {n}: ...")` (неизвестная метка, нет обязательного поля,
  битый JSON, дубль `source_id` внутри журнала). Допустимые значения по
  умолчанию: `block_id=""`, `run_id=""`, `prompt_version=""`, `created_at=""`,
  `position` отсутствует → пустые поля.
- Если журнал с таким sha уже в статусе `done` → вернуть `skipped=True` с его
  счётчиками и ничего не менять.
- Иначе `begin_journal` (недописанный сбросится) → строки: uid, запись,
  occurrence; коммиты батчами; в конце `finish_journal(...)`.
- Любая ошибка после `begin_journal` откатывает журнал целиком:
  `store.discard_journal(journal_id)` удаляет его occurrences, строку `journals`
  и записи, у которых не осталось ни одного occurrence, — «призраков» не
  остаётся; записи других журналов не затрагиваются.
- Пустой файл (нет непустых строк) импортируется как 0 записей с записью
  `journals` в статусе `done`; пустоту журнала обрабатывают `build`/`add`.
- `records_total` — строк журнала; `records_new` — сколько uid вставлено
  в `records` впервые (за всё время импорта); `records_dup` = total − new.
- `progress` вызывается после каждого батча с числом обработанных строк.

### `source/kb/units.py`

```python
def make_units(records: Sequence[dict], *, chunk_size: int = DEFAULT_UNIT_CHUNK) -> list[Unit]
```

Вход — как `Store.unplaced_records()`. Группировка: последовательные записи с
одинаковыми `(journal_id, doc, heading)` (heading = последний непустой элемент
`heading_path`) режутся на окна по `chunk_size` записей. Записи без heading
группируются по `(journal_id, doc)` и тоже режутся по `chunk_size`. `unit_id` —
`U%06d` подряд; `samples` — до 3 сводок (первая, средняя, последняя) без пустых.
Порядок юнитов совпадает с порядком входа.

### `source/kb/llm.py`

```python
class LLMError(RuntimeError): ...
class LLMUnavailable(LLMError): ...
class LLMParseError(LLMError): ...

class LLM:
    def __init__(self, *, base_url: str = "http://127.0.0.1:8080", model: str = "",
                 timeout: float = 300.0, temperature: float = 0.0, seed: int = 42,
                 max_tokens: int = 3072, retries: int = 2, think: bool = False) -> None
    base_url: str
    model: str
    calls: int
    errors: int
    def ensure_model(self) -> str
        # GET /v1/models; пустой model → первый id; чужой → LLMUnavailable; вернуть id
    def chat_json(self, *, system: str, user: str, schema: dict, name: str = "result") -> Any

class CachedLLM:
    def __init__(self, llm: LLM, cache_get: Callable[[str], str | None],
                 cache_put: Callable[..., None]) -> None
    def ensure_model(self) -> str
    def chat_json(self, *, system: str, user: str, schema: dict, name: str = "result") -> Any
    cache_hits: int

def prompt_hash(*, model: str, system: str, user: str, schema: dict, name: str = "result") -> str
```

- Транспорт — `urllib.request` как в `source/model.py`
  (`_urlopen(request, timeout)` — module-level функция для monkeypatch в тестах).
- `chat_json`: POST `/v1/chat/completions`; payload: `model`, `messages`
  (`system`/`user`), `temperature`, `seed`, `top_p: 1.0`, `max_tokens`,
  `chat_template_kwargs: {"enable_thinking": think}`, `response_format`
  (`type: json_schema`, `json_schema: {name, strict: true, schema}`).
- Ответ: `choices[0].message.content`; снять `<think>…</think>`; вытащить JSON
  (чистый, в ```json-обёртке, с текстом вокруг). Ошибка разбора → `LLMParseError`
  (retry до `retries` раз); транспорт/HTTP 5xx → `LLMError` (retry); сервер
  недоступен (`URLError`/timeout) → `LLMUnavailable` сразу.
- `CachedLLM`: `key = prompt_hash(model=llm.model, system, user, schema, name)`;
  попадание → `json.loads(cache_get(key))`, иначе `llm.chat_json(...)` и
  `cache_put(key, json.dumps(result, ensure_ascii=False), model=llm.model or "")`.
  `ensure_model()` делегирует и запоминает модель. `chat_json` — keyword-only
  аргументы `system,user,schema,name`.

### `source/kb/prompts.py`

```python
KB_PROMPT_VERSION = "2"

TOPICS_SCHEMA      # {"topics":[{"title","summary","keywords":[...]}]}
ASSIGN_SCHEMA      # {"assignments":[{"id","topic"}]}
MATCH_SCHEMA       # {"decisions":[{"pair","same":bool}]}
SUMMARY_SCHEMA     # {"summary","keywords":[...]}

def propose_topics_prompt(samples: Sequence[str], *, min_topics: int,
                          max_topics: int, context: str = "") -> str
def assign_prompt(topics: Sequence[Mapping[str, Any]],
                  items: Sequence[Mapping[str, Any]]) -> str
    # topics: {"id","title","summary"}; items: {"id","text"}
def match_pairs_prompt(pairs: Sequence[Mapping[str, Any]]) -> str
    # pairs: {"pair","a_title","a_summary","b_title","b_summary"}
def summarize_node_prompt(title: str, *, children: Sequence[Mapping[str, Any]] = (),
                          samples: Sequence[str] = ()) -> str
    # children: {"title","summary"}; samples: короткие сводки записей
```

Все промпты: русский язык, строгий JSON по схеме, никаких пояснений вне JSON.
`assign_prompt` обязан перечислить все `id` тем и все `id` элементов и
потребовать ровно одно назначение на элемент. `propose_topics_prompt` —
сколько тем (`min_topics`..`max_topics`), `title` без нумерации, `summary`
1–2 предложения, 3–8 `keywords`; в `context` передаётся, что это (верхний
уровень корпуса / подтемы узла «…»).

### `source/kb/build.py`

```python
@dataclass
class BuildStats:
    records: int = 0
    units: int = 0
    topics: int = 0
    nodes_created: int = 0
    splits: int = 0
    fallback_splits: int = 0
    unresolved: int = 0
    refreshed: int = 0

@dataclass
class BuildResult:
    imports: list[ImportResult]
    tree: BuildStats

@dataclass
class SplitStats:
    nodes_created: int = 0
    splits: int = 0
    fallback_splits: int = 0
    unresolved: int = 0

def split_oversized(store: Store, llm, node_id: int, *, leaf_cap: int = DEFAULT_LEAF_CAP,
                    max_depth: int = DEFAULT_MAX_DEPTH, batch_size: int = DEFAULT_BATCH_SIZE,
                    stats: SplitStats | None = None) -> SplitStats
def refresh_dirty(store: Store, llm, *, limit: int | None = None) -> int
def build_tree(store: Store, llm, *, leaf_cap: int = DEFAULT_LEAF_CAP,
               max_depth: int = DEFAULT_MAX_DEPTH, batch_size: int = DEFAULT_BATCH_SIZE,
               progress: Callable[[str], None] | None = None) -> BuildStats
def build_database(db_path: Path | str, journal_paths: Sequence[Path | str], llm: LLM, *,
                   overwrite: bool = False, leaf_cap: int = DEFAULT_LEAF_CAP,
                   max_depth: int = DEFAULT_MAX_DEPTH,
                   batch_size: int = DEFAULT_BATCH_SIZE,
                   progress: Callable[[str], None] | None = None) -> BuildResult
```

Алгоритмы:

- `build_database`: пути журналов проверяются до любых действий (нет файла →
  `FileNotFoundError`). Существующий файл без `overwrite` → `StoreError`.
  Сборка идёт во временный файл в каталоге цели (meta: `schema_version`,
  `created_at`, `kb_prompt_version`, `leaf_cap`, `max_depth`; импорт всех
  журналов; `CachedLLM(llm, store.cache_get, store.cache_put)`; `build_tree`;
  `llm_model`); на успехе временный файл атомарно заменяет целевой
  (`os.replace`). При любой ошибке временный файл (и его `-wal`/`-shm`)
  удаляется, существующая цель (в т.ч. при `overwrite`) остаётся нетронутой.
  Если записей нет — `StoreError` после очистки. Возвращает `BuildResult`.
- `build_tree`: требует, чтобы `store.top_nodes()` был пуст (иначе
  `StoreError`). Записи — `store.unplaced_records()`; если пусто → пустой
  `BuildStats`. Создаёт корень `title="Корпус"` (depth 0), затем:
  1. `samples` — стратифицированная выборка до 60 сводок; `propose_topics_prompt`
     (`min=5`, `max=15`, `context` про весь корпус) → создать детей корня
     (depth 1). Ответ валиден, только если тем от `min_topics` до `max_topics`
     и их `normalize_title` уникальны; иначе он считается невалидным
     (`LLMParseError`/`LLMError`, но не `LLMUnavailable`!) → фолбэк: одна тема
     `Общее` (`unresolved += 1`).
  2. `units = make_units(records)`; батчами по `batch_size` назначить юниты
     темам (`assign_prompt`, элементы: id=unit_id, text=`heading` + `" | "` +
     joined samples, обрезать ~500 символов). Назначение валидно, только если
     перечислены все `id` батча ровно один раз и все темы из предложенных;
     невалидный ответ (структурно или по смыслу) → 1 повтор; после этого
     валидное подмножество сохраняется, непокрытые/с неизвестной темой →
     первая тема, `unresolved += 1`. Все записи юнита привязать к его теме
     (`attach_records`).
  3. Для каждой темы: `split_oversized(store, llm, node_id, ...)`.
     3b. Темы верхнего уровня, в поддереве которых не оказалось ни одной
     записи, удаляются; `BuildStats.topics` = число оставшихся тем.
  4. `refresh_dirty(store, llm)`; `BuildStats` заполнить.
- `split_oversized`: пока у узла прямых записей > `leaf_cap` и
  `node.depth < max_depth`:
  - `samples` — стратифицированная выборка до 40 сводок; `propose_topics_prompt`
    (`min=2`, `max=8`, `context=f"Подтемы внутри раздела «{title}»"`); создать
    детей (depth+1). Невалидный ответ → фолбэк.
  - назначение записей детям батчами (`assign_prompt`): внутри батча записи
    получают короткие локальные id `R1…R60` (uid в промпт не копируются, иначе
    модель теряет длинные хэши), text=сводка + при короткой сводке первые
    ~120 символов текста; после ответа id переводятся обратно в uid; ошибка
    разбора/невалидный → 1 повтор; нераспределённые → первому ребёнку,
    `unresolved += 1`; пустых детей не оставлять (удалить/не создавать).
  - перенести записи (attach к детям), `splits += 1`; рекурсивно вызвать для
    детей; `nodes_created` считать в переданный `SplitStats`.
  - **Фолбэк**: `LLMUnavailable` пробрасывается. При двух неудачах разбора
    подряд или пустом списке тем — детерминированно разрезать записи на куски
    по `leaf_cap` (сохраняя порядок), создать детей `Часть 1`, `Часть 2`, … с
    `dirty=True`, привязать; `fallback_splits += 1`. На `depth == max_depth`
    дробление не делается (узел остаётся с записями).
- `refresh_dirty`: для узлов с `dirty=1` (до `limit`): `summarize_node_prompt`
  с заголовками/сводками детей и сводками до 20 записей поддерева →
  `update_node(summary=..., keywords=..., dirty=False)`; при ошибке —
  шаблонная сводка из заголовков детей/записей, `dirty=False`, счётчик
  обработанных всё равно +1. Возвращает число обработанных узлов.
- Семантика ошибок: `LLMUnavailable` никогда не глотается — команда падает.

### `source/kb/merge.py`

```python
@dataclass
class MergeStats:
    journals_added: int = 0
    records_added: int = 0
    records_existing: int = 0
    occurrences_added: int = 0
    nodes_matched: int = 0
    nodes_added: int = 0
    records_merged: int = 0      # перенесённые/привязанные при слиянии записи
    splits: int = 0
    fallback_splits: int = 0
    refreshed: int = 0

@dataclass
class AddStats:
    imported: ImportResult
    pending: int = 0
    merge: MergeStats | None = None

def merge_store_into(target: Store, source: Store, llm, *,
                     leaf_cap: int = DEFAULT_LEAF_CAP, max_depth: int = DEFAULT_MAX_DEPTH,
                     batch_size: int = DEFAULT_BATCH_SIZE,
                     progress: Callable[[str], None] | None = None) -> MergeStats
def merge_databases(a_path, b_path, out_path, llm: LLM, *, overwrite: bool = False,
                    leaf_cap: int = DEFAULT_LEAF_CAP, max_depth: int = DEFAULT_MAX_DEPTH,
                    batch_size: int = DEFAULT_BATCH_SIZE,
                    progress: Callable[[str], None] | None = None) -> MergeStats
def add_journal(db_path, journal_path, llm: LLM, *, leaf_cap: int = DEFAULT_LEAF_CAP,
                max_depth: int = DEFAULT_MAX_DEPTH, batch_size: int = DEFAULT_BATCH_SIZE,
                progress: Callable[[str], None] | None = None) -> AddStats
```

- `merge_store_into(target, source, llm)`:
  1. **Данные**: journals из `source` сопоставить `target` по `sha256` (нет —
     создать с тем же sha/path/счётчиками, статус `done`; есть — использовать
     существующий id). Затем для каждого журнала source пройти
     `source.iter_occurrences(journal_id)`: `insert_record_if_new` (счётчики
     `records_added`/`records_existing`), `insert_occurrence` с
     переназначенным `journal_id` (счётчик `occurrences_added`).
  2. **Деревья**: если в `target` нет узлов — скопировать всё дерево `source`
     (новые id, `nodes_added`, `records_merged`), затем раздробить
     разросшиеся скопированные узлы; вернуть статистику. Если в `source` нет
     узлов — только данные. Иначе слить верхние узлы: для каждого верхнего
     узла `source` найти соответствующий верхний узел `target` (сопоставление
     ниже). **Корень всегда один**: если у `target` и `source` ровно по одному
     верхнему узлу, они считаются парой (даже при разных названиях — остаётся
     заголовок `target`); несовпавший верхний узел `source` переносится
     ребёнком корня `target`, а не вторым корнем. Для сопоставленной пары
     (a,b): записи `b` привязать к `a` только если uid ещё не привязан в
     `target` (иначе оставить как в `target`, `records_existing` не трогать);
     затем рекурсивно сопоставить детей `a` и `b`.
  3. **Сопоставление узлов** `match_nodes(a_nodes, b_nodes, llm)`:
     - нормализованные `title` совпали (`normalize_title`) → пара без LLM
       (каждый узел используется один раз);
     - для оставшихся: кандидаты с `title_similarity >= 0.2` (лучшие до 3 на
       узел b); пары отправить в `match_pairs_prompt` батчами (по ~20 пар);
       `same=true` → пара (первое вхождение, если узел уже занят — пропуск);
       ошибка LLM (кроме `LLMUnavailable`) → только детерминированные пары.
  4. **Копирование поддерева** `copy_subtree(b_id, target_parent_id)`: создать
     узел с теми же title/summary/keywords (dirty как в source), привязать
     записи `b` (кроме уже привязанных в `target`), рекурсивно детей.
  5. После слияния — `split_oversized` для затронутых узлов (сопоставленные
     узлы, где появились записи, и корни скопированных поддеревьев), затем
     `refresh_dirty`; агрегировать `splits/fallback_splits/refreshed`.
     Всё дерево-слияние выполнять в одной транзакции `target` (данные можно
     коммитить батчами до него). В `meta` результата обновляются `leaf_cap`,
     `max_depth`, `kb_prompt_version`, `llm_model`.
- `merge_databases`: `out` не должен совпадать с `a`/`b`; существующий `out`
  без `overwrite` → `StoreError`. Создать временный файл в каталоге `out`,
  скопировать туда `a` вместе с `a-wal`/`a-shm` (если есть — чтобы не
  потерять незачекпойнченный WAL), открыть `target` и `source` (B, readonly),
  обернуть `llm` в `CachedLLM(llm, target.cache_get, target.cache_put)`,
  вызвать `merge_store_into`, закрыть и атомарно `os.replace(tmp, out)`
  (старый `out` не удаляется заранее; при ошибке он остаётся целым, временный
  файл удаляется). Старые `out-wal`/`out-shm` убираются только после
  успешной замены. Статистика/сообщения — как в `merge_store_into`.
- `add_journal`:
  1. `store = Store.open(db_path)`; `imported = import_journal(store, journal_path)`.
     Если `imported.records_total == 0` и импорт не пропущен → строка журнала
     удаляется, поднимается `StoreError("journal has no records: ...")` (CLI
     выходит с кодом 2).
  2. `pending = store.unplaced_records()`; если пусто → `AddStats(imported, 0, None)`.
  3. Если в `store` нет дерева (`top_nodes()` пуст) — построить дерево прямо в
     `store`: `build_tree(store, CachedLLM(llm, store.cache_get, store.cache_put), ...)`;
     `pending` = все записи. Вернуть `AddStats(imported, pending_count, MergeStats(...))`
     (можно с `nodes_added` из BuildStats).
  4. Иначе: временная БД в `tempfile.TemporaryDirectory()` (в каталоге db);
     перенести туда `pending` (records + их occurrences + нужные journals;
     journal sha сохранить, чтобы слияние сопоставило журналы); собрать в ней
     дерево через `build_tree` с `CachedLLM(llm, store.cache_get, store.cache_put)`;
     затем `merge_store_into(store, temp_store, cached_main, ...)`; удалить temp.
     Вернуть `AddStats(imported, len(pending), merge_stats)`.
  5. Повторный `add` того же журнала: `imported.skipped=True`, `pending` пуст →
     ничего не меняется.
  6. После успешного `add` в `meta` основной БД обновляются `leaf_cap`,
     `max_depth`, `kb_prompt_version`, `llm_model`.

### `source/kb/cli.py` и `kb.py`

`kb.py` в корне модуля: `sys.exit(main())` из `source.kb.cli`.

Команды (argparse, подкоманды):

```
kb.py build  --journal J [J ...] --db D [--overwrite] [llm/caps flags]
kb.py add    --db D --journal J [J ...] [llm/caps flags]
kb.py merge  --a A --b B --out C [--overwrite] [llm/caps flags]
kb.py outline --db D [--node N] [--depth 2] [--json]
kb.py show    --db D NODE [--limit 50] [--json]
kb.py find    --db D QUERY [--limit 10] [--label факт|закон|умение] [--json]
kb.py record  --db D UID [--json]
kb.py path    --db D UID [--json]
kb.py stats   --db D [--json]
kb.py check   --db D
```

LLM/caps флаги: `--llm-url` (default `http://127.0.0.1:8080`), `--model`
(default ""), `--timeout` (300.0), `--max-tokens` (3072), `--leaf-cap` (20),
`--max-depth` (4), `--batch-size` (60).

- `cli.py` импортирует `LLM` как `from .llm import LLM`; конструктор
  `LLM(base_url=..., model=..., timeout=..., max_tokens=...)`. Команды
  `build/add/merge` сначала проверяют наличие входных файлов (журналов, `--db`
  для `add`, `--a`/`--b` для `merge`), и только потом создают LLM и вызывают
  `LLM.ensure_model()` — отсутствующий файл не маскируется ошибкой
  «модель недоступна». `LLMUnavailable` → сообщение в stderr и код 2.
- `find --label`: `Store.find_nodes` фильтра по метке не имеет, поэтому при
  `--label` узлы запрашиваются с запасом (`max(limit*5, 50)`), фильтруются по
  `labels_count` поддерева и обрезаются до `limit`; записи фильтрует
  `find_records(label=...)`.
- Коды выхода: `0` — успех; `2` — отказ/неверные аргументы/нет файла/
  модель недоступна/пустой журнал; `1` — прочие ошибки; `130` — Ctrl+C.
  Ошибки печатать в stderr как `error: ...`, без трейсбека.
- Вывод `--json`: `json.dumps(..., ensure_ascii=False, indent=2)`; объекты:
  - `stats` → `Store.overview()`;
  - `outline` → дерево `{"node": {...}, "children": [ ... ]}` (рекурсивно до
    `--depth`; без `--node` — от корня; если узлов нет — пустой объект/ошибка);
  - `show` → `{"node": {...}, "children": [{node_id,title,summary,depth,counts}],
    "records": [{uid,label,summary}]}`;
  - `find` → `{"nodes": [...], "records": [...]}`;
  - `record` → `{"record": {...}, "node": {...}|null, "occurrences": [...], "path": [...]}`;
  - `path` → `{"uid": ..., "path": [{"node_id","title"}, ...]}`.
- Текстовый вывод — краткий, читаемый (заголовки на русском): `outline` —
  отступы + `[id] title — записей N`; `show` — сводка, ключевые слова, дети,
  записи (до `--limit`); `find` — секции «Узлы:» и «Записи:» с id/path/сводкой;
  `record` — метка, summary, text, путь, источники (doc, block_id, смещения);
  `stats` — количество записей/журналов/узлов/листов, метки, unplaced;
  `check` — `ok` или список нарушений (код 1, если нарушения есть).
- `build/add/merge` печатают краткий отчёт (журналы, записей новых/дублей,
  узлов добавлено/сопоставлено, дроблений, обновлений сводок).

## 4. Масштаб и устойчивость

- Импорт — потоковый (не читает журнал целиком в память), коммиты батчами
  (`batch_size`), `PRAGMA journal_mode=WAL`, `foreign_keys=ON`.
- LLM-вызовы: батчи по `batch_size` (60) элементов; ответы кэшируются в
  `llm_cache` по `prompt_hash`, поэтому повторный запуск после обрыва не
  повторяет уже полученные ответы.
- `build`/`add`/`merge` идемпотентны по данным: повторный `add`/`merge` с тем
  же журналом не добавляет дублей.
- Никаких эмбеддингов и векторного поиска: поиск агента — по дереву + FTS5
  по заголовкам/сводкам/ключам узлов и по записям.
- Ошибки модели: `LLMUnavailable` — немедленный отказ (код 2);
  `LLMParseError`/невалидный JSON — повторы (внутри `LLM.chat_json`), затем
  фолбэк по правилам алгоритма; ничего не теряем (непокрытые записи
  привязываются к первому узлу/части).

## 5. Тесты

Тесты офлайн: без сети и без llama.cpp. LLM подменяется фейком с методом
`chat_json(*, system, user, schema, name="result")`; транспорт `llm.py` —
monkeypatch `_urlopen`. Каждый агент пишет тесты на свои файлы (pytest,
`tmp_path`). Запуск из каталога модуля:

```powershell
C:\Some_Projects\IP_project\module_database_maker\.venv\Scripts\python.exe -m pytest -q
```

Обязательно покрыть: uid/дедуп, importer (поток, skip, сброс недописанного
журнала), Store (узлы, attach/move, FTS, overview/check), units, LLM
(парсинг, повторы, кэш), промпты (все id в промпте), build (покрытие,
leaf_cap, fallback, max_depth), add (идемпотентность, новые записи, мини-дерево),
merge (непересекающиеся/пересекающиеся БД, `merge A A`, общий журнал, дубли
записей, сопоставление узлов, атомарность/`out` не портится при ошибке),
CLI (коды выхода, `--json`, `find`, `show`, `record`, `stats`, `check`).

## 6. Стиль

Python 3.11+ (в проекте 3.14), `from __future__ import annotations`, типы,
dataclasses, docstrings. Runtime — только stdlib. Логи — `logging`, не print
(кроме CLI-вывода). Никаких сетевых вызовов вне `llm.py`. Не менять файлы
вне `kb.py`, `source/kb/` и `tests/test_kb_*.py` (журнальная часть модуля и
другие модули — `module_pdf2md`, `module_searcher`, заглушки `module_tools`,
`module_learning`, `module_bench`, `module_web` — не трогаются).
