"""Чанкование корпуса, BM25-ретривер и RAG на эмбеддингах.

Поддерживаются три режима:

* ``bm25`` — лексический поиск (stdlib, без модели и сети);
* ``embeddings`` — dense-поиск по косинусной близости эмбеддингов;
* ``hybrid`` — взвешенная комбинация BM25 и косинусной близости
  (``alpha`` — вес BM25, ``1 - alpha`` — вес эмбеддингов).

:class:`HttpEmbeddings` работает с OpenAI-совместимым ``/v1/embeddings``
(например, Polza.ai), поддерживает API-ключ, батчи, повторы и дисковый кэш.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

_TOKEN_RE = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)
_DOC_MARKER_RE = re.compile(r"__(000\d)__")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")


def tokenize(text: str) -> list[str]:
    """Разбить текст на токены (нижний регистр, ё → е, цифры и слова)."""

    normalized = (text or "").lower().replace("ё", "е")
    return [tok for tok in _TOKEN_RE.findall(normalized) if len(tok) > 0]


@dataclass(frozen=True)
class Chunk:
    """Фрагмент очищенного документа."""

    chunk_id: str
    doc: str
    section: str
    text: str
    order: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc": self.doc,
            "section": self.section,
            "text": self.text,
        }


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Разбить слишком длинный абзац на куски с перекрытием."""

    pieces: list[str] = []
    start = 0
    length = len(text)
    step = max(1, chunk_size - overlap)
    while start < length:
        end = min(length, start + chunk_size)
        pieces.append(text[start:end].strip())
        if end >= length:
            break
        start += step
    return [p for p in pieces if p]


def _section_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Нарезать текст одной секции на чанки по абзацам с перекрытием."""

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            pieces = _split_long_text(paragraph, chunk_size, overlap)
            if pieces:
                chunks.extend(pieces[:-1])
                current = pieces[-1]
            continue
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            if tail and not paragraph.startswith(tail):
                candidate = f"{tail}\n\n{paragraph}".strip()
            else:
                candidate = paragraph
            if len(candidate) > chunk_size:
                tail = ""
                candidate = paragraph
        if len(candidate) > chunk_size:
            pieces = _split_long_text(candidate, chunk_size, overlap)
            if pieces:
                chunks.extend(pieces[:-1])
                current = pieces[-1]
            else:
                current = ""
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def chunk_markdown(
    markdown: str,
    *,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[Chunk]:
    """Нарезать объединённый ``cleaned.md`` на чанки с метаданными.

    Поддерживает формат вывода ``module_pdf2md``: документы разделены
    заголовком ``# <stem>`` и/или комментарием ``<!-- source: ... -->``,
    внутри используются заголовки ``##``/``###``. Код документа (``0002``,
    ``0004``, ``0005``) извлекается из имени файла/заголовка.
    """

    if chunk_size < 100:
        raise ValueError("chunk_size должен быть >= 100")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть в диапазоне 0..chunk_size-1")

    chunks: list[Chunk] = []
    current_doc = "unknown"
    current_section = ""
    section_lines: list[str] = []

    def flush_section() -> None:
        nonlocal section_lines
        body = "\n".join(section_lines).strip()
        section_lines = []
        if not body:
            return
        for piece in _section_chunks(body, chunk_size, overlap):
            text = piece
            if current_section and not text.startswith(current_section):
                text = f"{current_section}\n\n{piece}"
            chunks.append(
                Chunk(
                    chunk_id=f"c{len(chunks) + 1:04d}",
                    doc=current_doc,
                    section=current_section,
                    text=text,
                    order=len(chunks),
                )
            )

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if stripped.startswith("<!-- source:"):
            match = _DOC_MARKER_RE.search(stripped)
            if match:
                flush_section()
                current_doc = match.group(1)
                current_section = ""
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            if level == 1:
                flush_section()
                match = _DOC_MARKER_RE.search(title)
                current_doc = match.group(1) if match else title[:80]
                current_section = ""
                continue
            flush_section()
            current_section = title
            continue

        if stripped.startswith("<!--") and stripped.endswith("-->"):
            continue
        if not stripped:
            section_lines.append("")
            continue
        section_lines.append(line)

    flush_section()
    if not chunks:
        # Фолбэк: markdown без заголовков/маркеров документов.
        for piece in _section_chunks(markdown, chunk_size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"c{len(chunks) + 1:04d}",
                    doc="unknown",
                    section="",
                    text=piece,
                    order=len(chunks),
                )
            )
    return chunks


class BM25Index:
    """Обычный BM25Okapi по чанкам (без внешних зависимостей)."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 должен быть >= 0")
        if not 0 <= b <= 1:
            raise ValueError("b должен быть в диапазоне 0..1")
        self.chunks = list(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        for chunk in self.chunks:
            # Заголовок/раздел и код документа помогают лексическому поиску.
            text = f"{chunk.doc} {chunk.section}\n{chunk.text}"
            tokens = tokenize(text)
            counts = Counter(tokens)
            self._doc_tokens.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                self._doc_freq[term] += 1
        self._n = len(self.chunks)
        self._avgdl = (sum(self._doc_lens) / self._n) if self._n else 0.0
        self._idf = {
            term: math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freq.items()
        }

    def scores(self, query: str) -> list[float]:
        """Вернуть BM25-оценки для всех чанков в их порядке."""

        query_terms = tokenize(query)
        if not query_terms or not self.chunks or self._avgdl <= 0:
            return [0.0] * len(self.chunks)
        result: list[float] = []
        for counts, dl in zip(self._doc_tokens, self._doc_lens):
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            result.append(score)
        return result

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Вернуть топ-*top_k* чанков с положительной BM25-оценкой."""

        if top_k < 1:
            return []
        scored = [
            (index, score)
            for index, score in enumerate(self.scores(query))
            if score > 0.0
        ]
        scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].order))
        return [(self.chunks[index], float(score)) for index, score in scored[:top_k]]


class Embeddings(Protocol):
    """Провайдер эмбеддингов (например, OpenAI-совместимый сервер)."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Вернуть по одному вектору на каждый текст."""


class HttpEmbeddings:
    """Клиент ``/v1/embeddings`` OpenAI-совместимого сервера (stdlib).

    Поддерживает ``Authorization: Bearer``, батчи, повторы при сетевых/5xx
    ошибках и дисковый JSON-кэш по хэшу текста (чтобы не пересчитывать
    эмбеддинги чанков при повторных запусках). Без явной настройки CLI
    ретривер работает на BM25.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "",
        *,
        api_key: str = "",
        timeout: float = 120.0,
        batch_size: int = 16,
        cache_path: str | Path | None = None,
        retries: int = 2,
    ) -> None:
        if int(batch_size) < 1:
            raise ValueError("batch_size должен быть >= 1")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or ""
        self.timeout = float(timeout)
        self.batch_size = int(batch_size)
        self.retries = max(0, int(retries))
        self.cache_path = self._resolve_cache_path(cache_path)
        self._cache: dict[str, list[float]] | None = None

    def _resolve_cache_path(self, cache_path: str | Path | None) -> Path | None:
        if cache_path is None:
            return None
        path = Path(cache_path)
        if path.suffix.lower() == ".json":
            return path
        slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", self.model or "default")[:80]
        digest = hashlib.sha256(f"{self.base_url}\n{self.model}".encode("utf-8")).hexdigest()[:10]
        return path / f"embeddings_{slug}_{digest}.json"

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache is not None:
            return self._cache
        vectors: dict[str, list[float]] = {}
        if self.cache_path is not None and self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                raw = data.get("vectors") if isinstance(data, dict) else None
                if isinstance(raw, dict):
                    for key, vector in raw.items():
                        if isinstance(vector, list) and vector:
                            vectors[str(key)] = [float(x) for x in vector]
            except (OSError, ValueError, TypeError):
                vectors = {}
        self._cache = vectors
        return vectors

    def _save_cache(self, cache: Mapping[str, list[float]]) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_url": self.base_url,
            "model": self.model,
            "vectors": cache,
        }
        tmp_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.cache_path)

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"input": list(texts)}
        if self.model:
            payload["model"] = self.model
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                data = body.get("data") if isinstance(body, dict) else None
                if not isinstance(data, list):
                    raise RuntimeError("embeddings: неожиданный формат ответа")
                vectors: list[list[float]] = []
                for item in sorted(data, key=lambda row: row.get("index", 0)):
                    vector = item.get("embedding")
                    if not isinstance(vector, list) or not vector:
                        raise RuntimeError("embeddings: пустой или некорректный вектор")
                    vectors.append([float(x) for x in vector])
                if len(vectors) != len(texts):
                    raise RuntimeError("embeddings: число векторов не совпадает с числом текстов")
                return vectors
            except urllib.error.HTTPError as exc:
                snippet = ""
                try:
                    snippet = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_error = RuntimeError(f"embeddings HTTP {exc.code}: {snippet or exc.reason}")
                if exc.code in (400, 401, 403, 404, 422):
                    raise last_error from exc
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"embeddings недоступны: {exc.reason}")
            except Exception as exc:  # noqa: BLE001
                last_error = exc if isinstance(exc, RuntimeError) else RuntimeError(str(exc))
            if attempt < self.retries:
                time.sleep(0.5 * (attempt + 1))
        assert last_error is not None
        raise last_error

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        normalized = [str(text) for text in texts]
        cache = self._load_cache()
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in normalized]
        missing: list[tuple[str, str]] = []
        seen: set[str] = set()
        for key, text in zip(keys, normalized):
            if key not in cache and key not in seen:
                seen.add(key)
                missing.append((key, text))
        if missing:
            for start in range(0, len(missing), self.batch_size):
                batch = missing[start:start + self.batch_size]
                vectors = self._embed_batch([text for _, text in batch])
                if len(vectors) != len(batch):
                    raise RuntimeError("embeddings: число векторов не совпадает с размером батча")
                for (key, _), vector in zip(batch, vectors):
                    if not vector:
                        raise RuntimeError("embeddings: пустой вектор")
                    if cache:
                        expected_dim = len(next(iter(cache.values())))
                        if len(vector) != expected_dim:
                            raise RuntimeError("embeddings: размерность векторов не совпадает с кэшем")
                    cache[key] = vector
            self._save_cache(cache)
        vectors_out: list[list[float]] = []
        for key in keys:
            vector = cache.get(key)
            if vector is None:
                raise RuntimeError("embeddings: отсутствует вектор после вычисления")
            vectors_out.append(vector)
        return vectors_out


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("размерности эмбеддингов не совпадают")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridRetriever:
    """BM25-ретривер с опциональным гибридным ранжированием эмбеддингами."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        embedder: Embeddings | None = None,
        alpha: float = 0.5,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha должен быть в диапазоне 0..1")
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks, k1=k1, b=b)
        self.embedder = embedder
        self.alpha = float(alpha)
        self._chunk_vectors: list[list[float]] | None = None

    @property
    def mode(self) -> str:
        if self.embedder is None or self.alpha >= 1.0:
            return "bm25"
        if self.alpha <= 0.0:
            return "embeddings"
        return "hybrid_bm25_embeddings"

    def _ensure_chunk_vectors(self) -> list[list[float]]:
        if self.embedder is None:
            return []
        if self._chunk_vectors is None:
            texts = [f"{c.doc} {c.section}\n{c.text}" for c in self.chunks]
            self._chunk_vectors = self.embedder.embed(texts)
            if len(self._chunk_vectors) != len(self.chunks):
                raise RuntimeError("embedder вернул неверное число векторов для чанков")
        return self._chunk_vectors

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if top_k < 1 or not self.chunks:
            return []
        lexical = self.bm25.scores(query)
        if self.embedder is None or self.alpha >= 1.0:
            scored = [(i, s) for i, s in enumerate(lexical) if s > 0.0]
            scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].order))
            return [(self.chunks[i], float(s)) for i, s in scored[:top_k]]

        chunk_vectors = self._ensure_chunk_vectors()
        query_vector = self.embedder.embed([query])[0]
        max_lex = max(lexical) if lexical else 0.0
        combined: list[tuple[int, float]] = []
        for index, (chunk, lex) in enumerate(zip(self.chunks, lexical)):
            lex_norm = (lex / max_lex) if max_lex > 0 else 0.0
            cosine = _cosine(query_vector, chunk_vectors[index])
            emb_norm = (cosine + 1.0) / 2.0
            score = self.alpha * lex_norm + (1.0 - self.alpha) * emb_norm
            if score > 0.0:
                combined.append((index, score))
        combined.sort(key=lambda item: (-item[1], self.chunks[item[0]].order))
        return [(self.chunks[i], float(s)) for i, s in combined[:top_k]]

    @classmethod
    def from_cleaned_markdown(
        cls,
        path: str | Path,
        *,
        chunk_size: int = 1000,
        overlap: int = 150,
        embedder: Embeddings | None = None,
        alpha: float = 0.5,
    ) -> "HybridRetriever":
        markdown_path = Path(path)
        if not markdown_path.exists():
            raise FileNotFoundError(f"очищенный корпус не найден: {markdown_path}")
        text = markdown_path.read_text(encoding="utf-8")
        chunks = chunk_markdown(text, chunk_size=chunk_size, overlap=overlap)
        return cls(chunks, embedder=embedder, alpha=alpha)


class RetrieveChunksTool:
    """Инструмент агента ``retrieve_chunks`` (классический RAG по cleaned.md)."""

    name = "retrieve_chunks"
    description = (
        "Найти релевантные фрагменты очищенного корпуса учебных пособий по "
        "поисковому запросу (BM25, поиск по эмбеддингам или гибридный поиск — "
        "в зависимости от настроек). Возвращает до top_k чанков с указанием "
        "документа, раздела, оценки и текста."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Поисковый запрос на русском языке (термины, тема, формулировка задачи).",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
                "description": "Сколько фрагментов вернуть (1–10).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, retriever: HybridRetriever, *, default_top_k: int = 5, max_top_k: int = 10) -> None:
        if default_top_k < 1:
            raise ValueError("default_top_k должен быть >= 1")
        self.retriever = retriever
        self.default_top_k = min(int(default_top_k), int(max_top_k))
        self.max_top_k = int(max_top_k)

    def schema(self) -> dict[str, Any]:
        """Вернуть описание инструмента в формате OpenAI tools."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def call(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Выполнить поиск по аргументам вызова инструмента."""

        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return {
                "tool": self.name,
                "error": "параметр query обязателен и должен быть непустой строкой",
                "items": [],
            }
        raw_k = arguments.get("top_k", self.default_top_k)
        try:
            top_k = int(raw_k)
        except (TypeError, ValueError):
            top_k = self.default_top_k
        top_k = max(1, min(self.max_top_k, top_k))
        hits = self.retriever.search(query.strip(), top_k=top_k)
        items = [
            {
                "chunk_id": chunk.chunk_id,
                "doc": chunk.doc,
                "section": chunk.section,
                "score": round(score, 4),
                "text": chunk.text,
            }
            for chunk, score in hits
        ]
        return {
            "tool": self.name,
            "query": query.strip(),
            "retriever": self.retriever.mode,
            "items": items,
            "total_found": len(items),
            "limit": top_k,
        }
