# Контракт модуля `module_database_maker`

Документ обязателен к прочтению перед любой правкой. Он фиксирует решения,
имена, форматы и границы ответственности. Если контракт противоречит `TASK` —
побеждает `TASK`, но об этом нужно сообщить ведущему.

**Переопределение TASK от 2026-12-02.** Решением заказчика набор меток изменён
вопреки пунктам TASK 6/21/22/23: `численный факт` объединён с `факт`, а
прежняя совмещённая метка `факт/закон` разделена на `факт` + `закон`. Обе
устаревшие метки (`численный факт`, `факт/закон`) недопустимы. В этой части
побеждает решение заказчика, остальные пункты TASK действуют без изменений.

## 1. Цель

Реализовать модуль, который превращает папку с извлечённым текстом учебников
(`.md`/`.txt` от `module_pdf2md`) в единый машиночитаемый журнал атомарных
записей с маркировкой `факт` / `закон` / `умение` (числовое знание — тоже
`факт`), обрабатывая блоки текста окном из пяти блоков через локальный
llama.cpp сервер (OpenAI-совместимый HTTP API) с одной загруженной моделью.

## 2. Зафиксированные решения (не пересматривать)

| Решение | Значение |
|---|---|
| Вход | папка (или несколько путей), **каждый документ обрабатывается отдельно** |
| Порядок | файлы сортируются по имени; блоки нумеруются непрерывно по всей папке |
| Граница документа | окно **никогда** не переходит из документа в документ |
| `--no-think` | режим по умолчанию, `--think` — флаг для A/B (`chat_template_kwargs.enable_thinking`) |
| Маркировки | строго `факт`, `закон`, `умение` (никаких синонимов); устаревшие метки `численный факт` и `факт/закон` больше не допустимы по решению заказчика от 2026-12-02 (см. §1): `численный факт` объединён с `факт` (числовое значение с объектом/единицей/условиями остаётся `факт`), `факт/закон` разделён на `факт` + `закон` |
| Журнал | `journal.jsonl`, append-only, по одному JSON-объекту на строку |
| Запись файлов | только программа; модель возвращает JSON и ничего не пишет |
| Пункты TASK 49–52 | отсутствуют в задании (опечатка нумерации), не реализуем |
| Артефакты | `data/` не коммитится |
| Зависимости | `source/` — только stdlib (HTTP через `urllib`); тесты — `pytest` |

## 3. Файлы и владельцы

| Файл | Владелец | Что содержит |
|---|---|---|
| `source/schema.py` | **ведущий, менять нельзя** | `LABELS`, `normalize_label`, `dedup_key`, `Position`, `Block`, `ModelRecord`, `Record`, `BlockOptions`, `SourceDocument` |
| `source/config.py` | core | `Config`, `parse_args`, `BASE_DIR`, `ensure_dirs` |
| `source/logging_setup.py` | core | `setup_logging`, `JsonlEventLogger` |
| `source/blocks.py` | core | загрузка документов, нарезка, `blocks.json`, окно |
| `source/journal.py` | core | `Journal`, `StateStore` |
| `source/prompts.py` | extract | `PROMPT_VERSION`, системный промпт, `build_user_prompt`, `build_repair_prompt`, `RECORDS_SCHEMA` |
| `source/model.py` | extract | `Extractor`, `ModelReply`, `parse_response`, ошибки |
| `source/validation.py` | extract | `Validator`, `Issue`, `ValidationResult`, коды `E_*` |
| `source/pipeline.py` | pipeline | `Pipeline`, `RunSummary` |
| `run.py` | pipeline | CLI-вход, коды возврата |
| `review.py` | pipeline | ручная выборка записей (TASK 53) |
| `tests/` | qa | pytest, без сети и без запущенного llama.cpp сервера |
| `README.md` (модуля), корневой `README.md`, `AGENTS.md`, `.gitignore` | docs | документация |

Никто не редактирует файлы чужой зоны. Общие файлы (`schema.py`,
`CONTRACT.md`) не трогает никто, кроме ведущего.

## 4. Общие правила кода

- Python 3.14, `from __future__ import annotations` в каждом модуле.
- Стиль — как в `module_searcher`: `pathlib.Path`, `dataclasses`, `logging`
  с `%`-параметрами (не f-strings в логах), явные аннотации типов.
- Никаких импортов из `module_searcher`/`module_pdf2md` — модули изолированы.
- Все файлы читаются/пишутся как UTF-8 (`encoding="utf-8"`), JSON —
  `ensure_ascii=False`, стабильный порядок ключей.
- Windows-совместимость: не открывать файлы без `encoding`, не использовать
  POSIX-пути в строках, не полагаться на `os.fsync` на каталогах.
- Ошибки: транспортные/парсинга — исключения с понятным текстом; одна плохая
  запись не должна ронять прогон.
- Никаких глобальных изменяемых состояний, никаких сетевых вызовов на импорте.

## 5. Форматы файлов

### 5.1 `blocks.json`

```json
{
  "version": 1,
  "created_at": "2026-12-01T12:00:00+00:00",
  "input_sha256": "…",
  "input_paths": ["data/input"],
  "documents": [{"name": "algebra_7.md", "path": "data/input/algebra_7.md",
                 "sha256": "…", "chars": 123456, "blocks": 42}],
  "options": {"target_tokens": 1000, "min_tokens": 600,
              "max_tokens": 1400, "chars_per_token": 3.3},
  "blocks": [
    {"id": "B000001", "order": 1, "doc": "algebra_7.md",
     "heading_path": ["Глава 1", "§ 2"],
     "char_start": 1024, "char_end": 4520,
     "line_start": 31, "line_end": 96,
     "tokens_est": 998, "text": "…"}
  ]
}
```

Инварианты (обязательны к покрытию тестами):

1. `id == f"B{order:06d}"`, `order` идёт 1..N без пропусков.
2. `text` — **точный** срез исходного текста: `doc_text[char_start:char_end] == text`.
3. Блоки одного документа не пересекаются, идут по возрастанию и вместе
   покрывают весь текст документа без потерь (пустые/пробельные хвосты
   допускаются, но не более одного межблочного разделителя).
4. `heading_path` — стек markdown-заголовков, действующих в начале блока.
5. `line_start`/`line_end` — 1-based номера строк исходного файла.
6. `tokens_est == ceil(len(text) / chars_per_token)` (минимум 1).
7. Документы идут в порядке сортировки имён; блоки не смешиваются.

### 5.2 `journal.jsonl`

Одна строка — одна запись (TASK 5, 7, 33, 43):

```json
{"id": "E000001", "label": "закон",
 "summary": "Признак делимости на три",
 "text": "Число делится на 3 тогда и только тогда, когда сумма его цифр делится на 3.",
 "block_id": "B000042",
 "position": {"doc": "algebra_7.md", "heading_path": ["Глава 1", "§ 2"],
              "char_start": 41000, "char_end": 44300,
              "line_start": 310, "line_end": 355},
 "run_id": "20261201_120000", "prompt_version": "6",
 "created_at": "2026-12-01T12:04:11+00:00"}
```

- `id` — `E%06d`, сквозной по журналу.
- `label` — каноническая строка из `LABELS`.
- `position` — позиция блока `block_id`, а не всей книги.
- Журнал не содержит тем, конспектов, разделов и любых других уровней.

### 5.3 `state.json`

```json
{"version": 1, "run_id": "20261201_120000", "model": "<model id from /v1/models>",
 "prompt_version": "6", "input_sha256": "…", "blocks_sha256": "…",
 "options": {"target_tokens": 1000, "window": 2, "chars_per_token": 3.3,
             "grounding_min": 0.3, "verify_grounding": true},
 "last_block_id": "B000042", "next_index": 43, "processed": 43,
 "records": 57, "failed_blocks": [], "finished": false,
 "started_at": "…", "updated_at": "…"}
```

`next_index` — 0-based индекс следующего необработанного блока.
`processed` — сколько блоков обработано за всё время, включая повторные
попытки `--retry-failed`; значение только растёт и не обязано совпадать с
`next_index`.
`blocks_sha256` — SHA-256 канонического содержимого блоков (id, doc,
`heading_path`, `char_start`, `char_end`, `text` по порядку) плюс
`input_sha256` и опции нарезки; `created_at`, абсолютные пути и mtime файла в
хэш не входят, поэтому `--rebuild-blocks` + `--resume` остаётся совместимым.
`finished = (next_index >= len(blocks)) and not failed_blocks`.

## 6. API по файлам

### 6.1 `config.py`

```python
BASE_DIR = Path(__file__).resolve().parent.parent  # module_database_maker/

@dataclass
class Config:
    input_paths: list[Path] = field(default_factory=list)  # default: data/input
    recursive: bool = False
    data_dir: Path = BASE_DIR / "data"
    blocks_file: Path | None = None      # default data_dir/"blocks.json"
    journal_file: Path | None = None     # default data_dir/"journal.jsonl"
    state_file: Path | None = None       # default data_dir/"state.json"
    log_dir: Path | None = None          # default data_dir/"logs"

    model: str = ""                       # "" = взять id, который сообщает сервер
    llm_url: str = "http://127.0.0.1:8080"

    target_tokens: int = 1000
    min_block_tokens: int = 600
    max_block_tokens: int = 1400
    chars_per_token: float = 3.3
    window: int = 2

    num_predict: int = 3072
    temperature: float = 0.0
    seed: int = 42
    think: bool = False
    request_timeout: float = 300.0
    retries: int = 2
    repair_attempts: int = 1

    grounding_min: float = 0.30
    verify_grounding: bool = True
    max_summary_chars: int = 200
    min_text_chars: int = 20
    empty_streak_warn: int = 5

    resume: bool = False
    force: bool = False
    rebuild_blocks: bool = False
    retry_failed: bool = False
    limit: int | None = None
    dry_run: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None: ...   # fill blocks_file/journal_file/state_file/log_dir
    def block_options(self) -> BlockOptions: ...
    def ensure_dirs(self) -> None: ...      # create data_dir, log_dir, parents of files
    def as_dict(self) -> dict: ...          # paths -> str, для логов и state
```

`parse_args(argv=None) -> Config` — argparse со всеми полями выше.
`--model` — необязательное переопределение id, который сообщает сервер;
пустое значение (по умолчанию) означает «взять первый id из `GET /v1/models`».
Размер контекста задаётся при запуске llama.cpp сервера и в CLI отсутствует.
Флаги: `--input` (repeatable), `--recursive`, `--data-dir`, `--blocks-file`,
`--journal`, `--state-file`, `--log-dir`, `--model`, `--llm-url`,
`--target-tokens`, `--min-block-tokens`, `--max-block-tokens`,
`--chars-per-token`, `--window`, `--num-predict`, `--temperature`,
`--seed`, `--think/--no-think`, `--request-timeout`, `--retries`,
`--repair-attempts`, `--grounding-min`, `--verify-grounding/--no-verify-grounding`,
`--max-summary-chars`, `--min-text-chars`, `--empty-streak-warn`, `--resume`,
`--force`, `--rebuild-blocks`, `--retry-failed`, `--limit`, `--dry-run`,
`--log-level`.
Булевы — `argparse.BooleanOptionalAction`. Валидация: `100 <= target_tokens`,
`min_block_tokens <= target_tokens <= max_block_tokens`, `chars_per_token > 0`,
`window >= 1`, `retries >= 0`, `repair_attempts >= 0`, `limit is None or >= 1`,
`0 <= grounding_min <= 1`, `empty_streak_warn >= 0`. Ошибки — `parser.error(...)`.

### 6.2 `logging_setup.py`

Скопировать подход `module_searcher/source/logging_setup.py`, заменив имя
логгера на `"dbmaker"`:

```python
class JsonlEventLogger:
    def __init__(self, path: Path) -> None: ...
    def emit(self, event: str, **fields: object) -> None: ...

def setup_logging(log_dir: Path, run_id: str, level: str = "INFO")
    -> tuple[logging.Logger, JsonlEventLogger]: ...
```

### 6.3 `blocks.py`

```python
def discover_documents(inputs: Sequence[Path], recursive: bool = False) -> list[Path]: ...
def load_documents(inputs: Sequence[Path], recursive: bool = False) -> list[SourceDocument]: ...
def split_documents(documents: Sequence[SourceDocument], options: BlockOptions) -> list[Block]: ...
def estimate_tokens(text: str, chars_per_token: float) -> int: ...
def window_for(blocks: Sequence[Block], index: int, radius: int) -> list[Block]: ...
def build_blocks(inputs: Sequence[Path], cfg: Config) -> tuple[list[Block], dict]: ...
def save_blocks(path: Path, blocks: Sequence[Block], meta: dict) -> None: ...
def load_blocks(path: Path) -> tuple[list[Block], dict]: ...
```

Поведение:

- `discover_documents`: файлы `*.md`, `*.txt`, отсортированы по
  `(name.casefold(), name, str(path).casefold())`; `--recursive` — обход
  подпапок; пустой список — `FileNotFoundError` с перечнем путей. Одинаковые
  имена файлов в разных папках делаются уникальными внутри одной сборки:
  первый остаётся `x.md`, следующие получают префикс родительской папки
  (`b/x.md`, при новом конфликте — больше компонентов пути, в конце
  `x.md (2)`), чтобы окно и `position.doc` не путали два документа.
- `load_documents`: читает UTF-8 (BOM срезается), срезает `\r\n` → `\n`,
  `name` = (уникальное) имя файла, `file_sha256` = SHA-256 содержимого файла.
  Комбинированный `converted.md` от `docconvert` делится на секции по маркеру
  `<!-- source: <file> -->`: каждая секция — отдельный `SourceDocument` с
  именем из маркера, при этом `char_start/end` блоков обязаны быть смещениями
  **в исходном файле** (проверяется тестом). Если маркеров нет — файл целиком
  один документ.
- `split_documents`: нарезка ≈ `target_tokens` (TASK 2), атомарные единицы —
  абзацы; заголовок без текста приклеивается к следующему абзацу; таблицы,
  `$$…$$` и ``` ``` ```-блоки не разрываются (закрывающий фенс должен быть не
  короче открывающего); слишком большая единица делится по границам
  предложений, затем жёстко по символам на `max_tokens`.
  Блок не может состоять только из заголовков или пробелов: документ без
  содержательных единиц даёт **ноль** блоков (в `meta.documents` он остаётся с
  `"blocks": 0`) и предупреждение в лог.
- `window_for`: `blocks[max(0, i-radius): i+radius+1]` **внутри документа**:
  индексы обрезаются по первому/последнему блоку того же `doc` (TASK 9–11);
  `IndexError` при неверном `index`.
- `build_blocks`: `meta` по формату 5.1, `input_sha256` = SHA-256 от
  конкатенации `name + "\x1f" + file_sha256` по всем документам.
- `save_blocks`/`load_blocks`: атомарная запись (tmp + `os.replace`),
  `ValueError` при `version != 1` или битой структуре.

### 6.4 `journal.py`

```python
class Journal:
    def __init__(self, path: Path, logger: logging.Logger | None = None) -> None: ...
    def load(self) -> None: ...                     # индексирует существующие записи
    @property
    def records(self) -> list[Record]: ...
    def __len__(self) -> int: ...
    def next_id(self) -> str: ...                   # "E%06d"
    def has_duplicate(self, summary: str, text: str) -> bool: ...
    def append(self, record: Record) -> None: ...   # flush + os.fsync
    def snapshot_json(self, path: Path) -> int: ... # массив записей, атомарно

class StateStore:
    @staticmethod
    def load(path: Path) -> dict | None: ...
    @staticmethod
    def save(path: Path, state: dict) -> None: ...  # tmp + os.replace
```

- `load`: читает файл побайтно и декодирует каждую строку строго как UTF-8;
  пустые строки и строки с битым UTF-8/невалидным JSON логирует
  предупреждением с номером строки и **пропускает** (не оставляет
  повреждённый текст в памяти). Обрезанный хвост после падения не мешает
  следующей записи: `append` сначала завершает файл переводом строки, если
  его нет.
- `next_id` монотонен даже после обрезанного хвоста: номер из последней
  неполной строки (шаблон `"id": "E%06d"`) учитывается, поэтому id не
  переиспользуется.
- Дедупликация — `schema.dedup_key`, множество ключей в памяти.
- `append` добавляет ровно одну строку, не переписывает файл.
- `snapshot_json` — для удобного чтения итога (TASK 55), канонический файл
  остаётся JSONL.
- Известное ограничение: `load()` не перепроверяет метки, поэтому вручную
  отредактированный или устаревший журнал всё равно будет прочитан; защитой
  от расширения журнала служит проверка `prompt_version` при `--resume`
  (6.8), а не валидация при загрузке.

### 6.5 `prompts.py`

```python
PROMPT_VERSION = "6"          # менять при любой правке формулировок
SYSTEM_PROMPT: str
def build_user_prompt(window: Sequence[Block], central_id: str) -> str: ...
def build_repair_prompt(window: Sequence[Block], central_id: str,
                        invalid: ModelRecord, issues: Sequence[str]) -> str: ...
RECORDS_SCHEMA: dict          # JSON schema для `response_format` json_schema
```

Требования к системному промпту (дословно покрыть пункты TASK):

- извлекать знания **только из центрального блока**; остальные — только
  контекст для понимания обрывов и местоимений (12–14, 34);
- не использовать внешние знания, конспекты, темы, прошлые ответы (15);
- нет знаний — пустой массив (16);
- атомарность: одно знание = одна запись, не склеивать независимое,
  не дробить теряющее смысл (17–19);
- три метки и критерии (21–22) — по переопределению заказчика из §1, а не
  дословно по TASK; `факт` — определение/утверждение/свойство/
  классификация/состав/понятие, а также числа, даты и доли; `закон` —
  правило/закономерность/причинно-следственная связь/формула (23–25);
  действие ученика, только при прямом указании/алгоритме/упражнении (26–29);
- правило выбора между `факт` и `закон`: `закон` ставится только если в самой
  записи есть условие и следствие (или две величины и характер связи); при
  сомнении выбирается `факт` — без этого правила модель иначе массово помечает
  «законом» описания подходов, моделей и перечни;
- полнота записи (22, 25, 27–28): у знания с числом — значение, объект/величина,
  единица и условия ровно как в блоке; у закона/правила условия и следствие
  вместе плюс оговорки/исключения, если они есть; у умения — действие, его
  объект и условия/критерий правильного применения, а не голый глагол;
- `summary` — несколько слов по сути (30);
- `text` — самостоятельный, без «см. выше/ранее/предыдущее» (31);
- ничего не добавлять сверх учебника и окна (32);
- `block_id` — строго id центрального блока (33).
- Язык записей — язык учебника (русский), метки — строго из `LABELS`.
- Не извлекать мета-текст о самом тексте: цель/структура статьи, «в статье
  рассматривается», «авторы делают попытку», ссылки на разделы, рисунки,
  таблицы, литературу, УДК и выходные данные.

`build_user_prompt` рендерит **ровно то окно, которое ему передали**: все блоки
по порядку, без дополнительного обрезания (радиус задаёт `cfg.window` в
`pipeline`). При окне радиуса 2 это 5 блоков (или меньше на краях):

```
Окно (блоки идут по порядку):
<<<BLOCK B000001 | КОНТЕКСТ ДО>>>
...
<<<BLOCK B000003 | ЦЕНТРАЛЬНЫЙ>>>
...
<<<BLOCK B000005 | КОНТЕКСТ ПОСЛЕ>>>
Центральный блок: B000003
```

В промпт **запрещено** включать записи журнала, прошлые ответы модели, темы,
оглавление или любые производные конспекты.

`RECORDS_SCHEMA`:

```python
{"type": "object",
 "properties": {"records": {"type": "array", "items": {
     "type": "object",
     "properties": {"label": {"type": "string", "enum": list(LABELS)},
                    "summary": {"type": "string"},
                    "text": {"type": "string"},
                    "block_id": {"type": "string"}},
     "required": ["label", "summary", "text", "block_id"]}}},
 "required": ["records"]}
```

### 6.6 `model.py`

```python
class ModelUnavailable(RuntimeError): ...
class ModelError(RuntimeError): ...
class ModelParseError(ModelError): ...

@dataclass
class ModelReply:
    records: list[ModelRecord]
    raw: str
    thinking: str = ""
    prompt_tokens: int | None = None
    eval_tokens: int | None = None
    latency_s: float = 0.0

def parse_response(content: str) -> list[ModelRecord]: ...

class Extractor:
    def __init__(self, cfg: Config, logger, events) -> None: ...
    def ensure_model(self) -> None: ...
    def extract(self, window: Sequence[Block], central_id: str) -> ModelReply: ...
    def repair(self, window: Sequence[Block], central_id: str,
               invalid: ModelRecord, issues: Sequence[str]) -> ModelReply: ...
```

- Клиент — только stdlib (`urllib.request`, `urllib.error`, `json`), без
  сторонних пакетов. Базовый URL — `cfg.llm_url` (по умолчанию
  `http://127.0.0.1:8080`); размер контекста задаётся при запуске сервера.
- `ensure_model`: `GET {base}/v1/models` (форматы `{"data":[{"id": ...}]}` и
  `{"models":[{"id"|"model"|"name": ...}]}`). Если `cfg.model` пуст — берётся
  первый id из списка и записывается обратно в `cfg.model`; если задан —
  проверяется, что он есть в списке, иначе `ModelUnavailable` с перечнем
  доступных. Пустой список — тоже `ModelUnavailable`. Тексты ошибок
  подсказывают запуск `llama-server -m <model.gguf> --port 8080`.
- `extract`: `POST {base}/v1/chat/completions`, тело:
  `{"model": cfg.model, "messages": [system, user], "temperature": cfg.temperature,
  "seed": cfg.seed, "top_p": 1.0, "max_tokens": cfg.num_predict,
  "chat_template_kwargs": {"enable_thinking": cfg.think},
  "response_format": {"type": "json_schema", "json_schema": {"name": "records",
  "strict": true, "schema": RECORDS_SCHEMA}}}`. Поля `think`/`options` не
  отправляются. Таймаут — `cfg.request_timeout`.
- Ошибки: отказ соединения / DNS / таймаут → `ModelUnavailable` с текстом
  `cannot reach llama.cpp server at <url>; start it with: llama-server -m
  <model.gguf> --port 8080`; HTTP 4xx/5xx → `ModelError` с кодом и сниппетом
  тела ответа.
- Ответ: `choices[0].message.content` — строка JSON; `choices[0].message
  .reasoning_content` (если есть) попадает в `ModelReply.thinking`; токены —
  `usage.prompt_tokens` / `usage.completion_tokens`.
- До `cfg.retries + 1` попыток на транспортные ошибки и `ModelParseError`;
  каждая попытка — событие `model_call`/`model_error`/`model_parse_error`.
- `parse_response`: снять `<think>…</think>`, ```json-обёртки, перебрать **все**
  кандидаты JSON в ответе; принять первый, который целиком разбирается в
  `{"records": [...]}` или список; битый кандидат не прерывает перебор, а
  запоминается как причина финального `ModelParseError`. Каждый элемент →
  `ModelRecord` (все 4 поля — непустые строки). Пустой массив — валидный ответ.
- `--think` — экспериментальный флаг A/B: рассуждения могут съесть бюджет
  `--num-predict`, и тогда `message.content` приходит пустым (рассуждение — в
  `message.reasoning_content` или в inline `<think>`-тегах). `Extractor`
  распознаёт «только thinking» и сообщает в ошибке про
  `--num-predict`/`--no-think`.
- `repair`: тот же вызов с `build_repair_prompt`, возвращает `ModelReply`;
  pipeline берёт `reply.records[0]`.

### 6.7 `validation.py`

```python
@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    def __str__(self) -> str: ...   # "E_CODE: message"

@dataclass
class ValidationResult:
    ok: bool
    issues: list[Issue]
    def error_text(self) -> str: ...  # по одной строке на Issue

class Validator:
    def __init__(self, cfg: Config, journal: Journal) -> None: ...
    def validate(self, record: ModelRecord, window: Sequence[Block],
                 central_id: str) -> ValidationResult: ...
```

Коды и правила (TASK 36–42):

| Код | Условие ошибки |
|---|---|
| `E_LABEL` | `normalize_label(record.label)` вернул `None` (36) |
| `E_SUMMARY_EMPTY` | пустое/пробельное описание (37) |
| `E_SUMMARY_TOO_LONG` | длиннее `cfg.max_summary_chars` |
| `E_SUMMARY_REFERENCE` | описание — отсылка («см.», «там же», «выше») |
| `E_TEXT_EMPTY` / `E_TEXT_SHORT` | пусто / короче `cfg.min_text_chars` (38) |
| `E_TEXT_REFERENCE` | «см.», «смотри», «как сказано выше», «как указано выше», «предыдущ… пункт/правило/раздел/запись», «там же» (31) |
| `E_BLOCK_UNKNOWN` | `block_id` нет среди блоков окна (39) |
| `E_BLOCK_NOT_CENTRAL` | `block_id != central_id` (40) |
| `E_DUPLICATE` | `journal.has_duplicate(summary, text)` (41–42) |
| `E_NOT_GROUNDED` | `verify_grounding` и доля char-3-грамм записи, найденных в **центральном** блоке, `< grounding_min`; либо число из записи отсутствует в центральном блоке (32) |
| `E_INTERNAL` | страховочный код: валидатор поймал непредвиденное исключение и не должен ронять прогон |

- Метка в `ValidationResult` не переписывается: pipeline берёт каноническую
  через `normalize_label`.
- `E_NOT_GROUNDED` сообщение содержит фактическое значение сходства и/или
  отсутствующее число — это уходит в repair-промпт.
- Grounding — это доля триграмм записи, покрытых центральным блоком
  (`sum(min(count_записи, count_блока)) / sum(count_записи)`), а не косинус на
  всё окно: дословная цитата даёт ≈1.0 независимо от длины записи, а запись,
  скопированная из соседнего блока, даёт ≈0 и отклоняется.
- Порог grounding — мягкий: при `verify_grounding=False` проверка пропускается.
- **Repair только для исправимых кодов.** Модель получает запись на починку
  лишь если все коды входят в `{E_LABEL, E_SUMMARY_EMPTY, E_SUMMARY_TOO_LONG,
  E_SUMMARY_REFERENCE, E_TEXT_EMPTY, E_TEXT_SHORT, E_TEXT_REFERENCE,
  E_NOT_GROUNDED}`. `E_DUPLICATE`, `E_BLOCK_UNKNOWN`,
  `E_BLOCK_NOT_CENTRAL` — отказ без обращения к модели (иначе пересказ
  «исправлял» бы дубликат). После успешного repair запись валидируется заново
  целиком, включая дедупликацию.

### 6.8 `pipeline.py`

```python
@dataclass
class RunSummary:
    run_id: str
    started: str = ...
    finished: str = ""
    blocks_total: int = 0
    processed_blocks: int = 0
    empty_blocks: int = 0
    records_accepted: int = 0
    records_repaired: int = 0
    records_rejected: int = 0
    duplicates: int = 0
    errors: int = 0
    labels: dict[str, int] = field(default_factory=dict)
    model_calls: int = 0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    elapsed_s: float = 0.0
    def as_dict(self) -> dict: ...

class Pipeline:
    def __init__(self, cfg: Config, logger, events, run_id: str) -> None: ...
    def run(self) -> RunSummary: ...
```

Алгоритм `run()`:

1. Блоки: если `cfg.force or cfg.rebuild_blocks or not blocks_file.exists()` —
   `load_documents` + `build_blocks` + `save_blocks`. Иначе `load_blocks`.
   Свежесть `blocks.json` проверяется по трём уровням: запрошенные
   `meta.input_paths` против `cfg.input_paths`, найденные файлы против
   `meta.documents[].path`, и SHA-256 каждого файла против
   `meta.documents[].sha256`. Правка содержимого уже существующего входа
   обнаруживается по хэшу. При расхождении обычный прогон пересобирает блоки
   с предупреждением, а `--resume`/`--retry-failed` — `SystemExit` с
   предложением `--rebuild-blocks`/`--force`. Старый `blocks.json` без
   `input_paths`/`sha256` считается совместимым (проверка только по путям).
   `--dry-run` — только построить/загрузить блоки, вывести статистику и выйти.
2. `Extractor.ensure_model()` (кроме `--dry-run`) — до загрузки/записи state и
   до проверки совместимости `--resume`: разрешает `cfg.model` из `/v1/models`
   (пустой `cfg.model` заполняется id с сервера), чтобы в `state.json` и при
   сравнении на возобновлении участвовал один и тот же id. Затем
   `Journal.load()`. `StateStore.load()`.
3. Совместимость возобновления: `model`, `prompt_version`, `input_sha256`,
   `blocks_sha256`, ключи options (`target_tokens`, `window`,
   `chars_per_token`, `grounding_min`, `verify_grounding`).
   - state есть **или** журнал непуст, `--resume` нет, `--force` нет,
     `--retry-failed` нет → `SystemExit` с текстом «найден незавершённый
     прогон; используйте --resume или --force».
   - `--retry-failed` сам по себе разрешает продолжение (не требует
     `--resume`).
   - несовместимо и `--resume` → `SystemExit` с перечнем расхождений.
   - состояние и журнал сверяются: если `state.records > len(journal)` —
     `SystemExit` (журнал потерян/обрезан, продолжать нельзя); если наоборот
     журнал длиннее — предупреждение и работа с реальным числом записей.
   - `--force` → бэкап `journal.jsonl`/`state.json` в `data/backup_<ts>/`,
     очистка журнала и state, `next_index = 0`.
4. Цикл по блокам начиная с `next_index` (или по `failed_blocks` при
   `--retry-failed`), не более `cfg.limit` блоков за запуск:
   - `window = window_for(blocks, i, cfg.window)`;
   - `reply = extractor.extract(window, block.id)`; при `ModelError` после
     ретраев — блок в `failed_blocks`, `summary.errors += 1`, продолжаем;
     `ValueError` при сборке промпта — тот же путь (блок падает, прогон идёт);
   - пустой `reply.records` → `summary.empty_blocks += 1`, событие
     `block_empty`; при серии `>= empty_streak_warn` — `logger.warning`;
     счётчик серии сбрасывается, если модель вернула хотя бы одну запись
     (даже отклонённую);
   - для каждой записи: `Validator.validate`; при ошибках, остатке
     `repair_attempts` и только исправимых кодах — `extractor.repair`,
     повторная валидация (успешный repair → `summary.records_repaired += 1`);
   - валидная запись → `Record(id=journal.next_id(), label=canonical,
     position=block.position(), run_id, prompt_version, created_at=UTC ISO)`,
     `journal.append`, счётчики и событие `record_accepted`;
   - отклонённая → `records_rejected`, событие `record_rejected` с кодами;
   - после блока: обновить и сохранить `state.json` (формат 5.3),
     событие `block_done`.
5. В конце: `journal.snapshot_json(data_dir/"journal.json")`,
   `summary.finished`, `elapsed_s`, событие `run_end`.
   `finished = (next_index >= len(blocks)) and not failed_blocks`. Если
   остались `failed_blocks`, лог перечисляет их, а `--resume` без других
   незавершённых блоков автоматически повторяет именно их.

Требования: строго последовательная обработка (детерминизм), журнал не
передаётся модели никогда, `state` пишется после каждого блока, все
исключения логируются, а не глотаются молча.

### 6.9 `run.py`

```python
def main(argv: list[str] | None = None) -> int: ...
```

- `parse_args`, `ensure_dirs`, `run_id = datetime.now().strftime("%Y%m%d_%H%M%S")`,
  `setup_logging`, `Pipeline.run()`.
- Ошибка `OSError` на старте (`ensure_dirs`/`setup_logging`, например
  `data/` занят файлом) — сообщение в stderr и код `2` без трейсбека
  (трейсбек только при `--log-level DEBUG`).
- Коды: `0` — успех (`summary.errors == 0`), `1` — были ошибки
  (упавшие блоки после ретраев, сбой записи state/снапшота),
  `2` — `ModelUnavailable`/`FileNotFoundError`/`SystemExit` от
  несовместимого resume, `130` — `KeyboardInterrupt`. Отдельные отклонённые
  или дублирующиеся записи сами по себе код не меняют: они учтены в
  `records_rejected`/`duplicates` и в `events_*.jsonl`.
- Печатать пути логов, как в `module_searcher/run.py`.

### 6.10 `review.py`

CLI для TASK 53: `--journal`, `--blocks`, `--per-label N` (default 5),
`--stats`, `--seed` (default 42). Печатает для каждой метки N случайных
записей: id, summary, block_id, позицию, текст записи и текст центрального
блока (по `char_start:char_end` из blocks.json). `--stats` — количество по
меткам, min/median/max длины текста/описания, число записей на документ.
Не требует llama.cpp сервера и не меняет файлы. Отсутствующий или пустой журнал — код
`1` и подсказка про `--journal` в обоих режимах (`--stats` и выборка).

## 7. Тесты (обязательный минимум)

`tests/` + `requirements-dev.txt` (`pytest>=8.0`). Команда:

```powershell
cd module_database_maker
python -m pytest -q
```

Покрыть:

1. `test_blocks.py`: инварианты 5.1 (1–7), окно на краях документа, заголовок
   приклеен, fence/таблица не разорваны, `converted.md` с маркерами.
2. `test_journal.py`: `id`, append/load, дубли, битая последняя строка,
   resume, `--force`-бэкап (эмуляция), атомарный state.
3. `test_validation.py`: по кейсу на каждый `E_*`, нормализация меток
   (`ФАКТ`, `  Закон.  `, отказ для устаревших `численный факт` и
   `факт/закон`), числа/grounding.
4. `test_prompts.py`: ровно 5 блоков, центральный помечен, журнал не утёк,
   `RECORDS_SCHEMA` соответствует `LABELS`.
5. `test_model.py`: парсинг чистого JSON, ```json-обёртки, текста вокруг,
   `<think>`, битого JSON, пустого массива.
6. `test_pipeline.py`: фейковый extractor (monkeypatch), 2 документа,
   журнал/state/summary, повторный `--resume` без дублей, repair-путь,
   `failed_blocks`, `--limit`, `--dry-run`.

Тесты не ходят в сеть, не требуют запущенного llama.cpp сервера, работают в `tmp_path`, не читают
`data/` и не пишут в репозиторий.

## 8. Документация (docs)

- `module_database_maker/README.md`: назначение, алгоритм (окно, метки,
  валидация), форматы, все флаги таблицей, примеры запуска, ограничения.
- Корневой `README.md`: модуль из «заготовок» → реализованный, краткий раздел,
  ссылка на README модуля.
- `AGENTS.md`: убрать из списка заглушек, добавить команды и подводные камни.
- `.gitignore`: `module_database_maker/data/`.

## 9. Что считается «готово»

- `python -m pytest -q` — зелёный.
- `python run.py --help` — без ошибок, все флаги.
- `python run.py --dry-run --input <папка>` — строит блоки, печатает статистику.
- `python run.py --limit 3` с запущенным llama.cpp сервером — пишет журнал и state,
  повторный запуск с `--resume` продолжает без дублей.
- `python review.py --per-label 2` — печатает записи с блоками.

## 10. Отчёт исполнителя

В результате указать: изменённые файлы, что проверено (команды и результат),
какие места контракта остались непокрытыми и почему. Коммит — обязателен.