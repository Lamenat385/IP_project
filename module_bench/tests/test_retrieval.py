from __future__ import annotations

import json

import pytest

from conftest import SAMPLE_CLEANED_MD
from source.bench.budget import fit_payload
from source.bench.retrieval import (
    BM25Index,
    HybridRetriever,
    RetrieveChunksTool,
    chunk_markdown,
    tokenize,
)


def test_chunk_markdown_preserves_documents_and_sections() -> None:
    chunks = chunk_markdown(SAMPLE_CLEANED_MD, chunk_size=300, overlap=50)
    assert len(chunks) >= 4
    docs = {chunk.doc for chunk in chunks}
    assert docs == {"0002", "0005"}
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(chunk.section for chunk in chunks)
    ellipse_chunks = [c for c in chunks if c.doc == "0005" and "Эллипс" in c.section]
    assert ellipse_chunks
    assert any("сумма расстояний до двух фокусов" in c.text for c in ellipse_chunks)
    # Идентификаторы уникальны и упорядочены.
    assert [c.chunk_id for c in chunks] == [f"c{i:04d}" for i in range(1, len(chunks) + 1)]


def test_chunk_markdown_validates_arguments() -> None:
    with pytest.raises(ValueError):
        chunk_markdown("text", chunk_size=50)
    with pytest.raises(ValueError):
        chunk_markdown("text", chunk_size=200, overlap=200)


def test_tokenize_normalizes_case_and_yo() -> None:
    tokens = tokenize("НЕОПРЕДЕЛЁННОСТЬ 0/0, Предел-функции!")
    assert "неопределенность" in tokens
    assert "предел" in tokens
    assert "функции" in tokens
    assert "0" in tokens


def test_bm25_finds_relevant_chunks() -> None:
    chunks = chunk_markdown(SAMPLE_CLEANED_MD, chunk_size=300, overlap=50)
    retriever = HybridRetriever(chunks)
    assert retriever.mode == "bm25"
    hits = retriever.search("эллипс фокусы эксцентриситет", top_k=3)
    assert hits
    top_chunk, top_score = hits[0]
    assert top_chunk.doc == "0005"
    assert "Эллипс" in top_chunk.section
    assert top_score > 0

    hits_limit = retriever.search("неопределенность предел лопиталь", top_k=2)
    assert hits_limit
    assert hits_limit[0][0].doc == "0002"
    assert "Предел" in hits_limit[0][0].section
    assert len(hits_limit) <= 2

    assert retriever.search("совершенно отсутствующий термин", top_k=3) == []
    # Повторный запрос детерминирован.
    assert [(c.chunk_id, s) for c, s in retriever.search("эллипс фокусы", 3)] == [
        (c.chunk_id, s) for c, s in retriever.search("эллипс фокусы", 3)
    ]


def test_bm25_index_scores_and_validation() -> None:
    chunks = chunk_markdown(SAMPLE_CLEANED_MD, chunk_size=300, overlap=50)
    index = BM25Index(chunks)
    scores = index.scores("эллипс")
    assert len(scores) == len(chunks)
    assert any(score > 0 for score in scores)
    assert index.search("эллипс", top_k=0) == []
    with pytest.raises(ValueError):
        BM25Index(chunks, b=1.5)
    with pytest.raises(ValueError):
        BM25Index(chunks, k1=-1)


class FakeEmbeddings:
    """Простая детерминированная заглушка эмбеддингов для проверки гибрида."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lower = text.lower()
            ellipse = any(word in lower for word in ("эллипс", "фокус", "гипербол"))
            limit = any(word in lower for word in ("предел", "неопредел", "лопитал"))
            vectors.append([1.0 if ellipse else 0.0, 1.0 if limit else 0.0, 0.1])
        return vectors


def test_hybrid_retriever_uses_embeddings_when_configured() -> None:
    chunks = chunk_markdown(SAMPLE_CLEANED_MD, chunk_size=300, overlap=50)
    embedder = FakeEmbeddings()
    hybrid = HybridRetriever(chunks, embedder=embedder, alpha=0.2)
    assert hybrid.mode == "hybrid_bm25_embeddings"
    hits = hybrid.search("фокусы", top_k=3)
    assert hits
    assert hits[0][0].doc == "0005"
    assert embedder.calls  # эмбеддинги чанков и запроса вычислены
    # alpha=1.0 вырождается в чистый BM25-режим; alpha=0.0 — в чистый dense.
    pure_bm25 = HybridRetriever(chunks, embedder=embedder, alpha=1.0)
    bm25_only = HybridRetriever(chunks)
    assert [c.chunk_id for c, _ in pure_bm25.search("эллипс", 3)] == [
        c.chunk_id for c, _ in bm25_only.search("эллипс", 3)
    ]
    dense = HybridRetriever(chunks, embedder=embedder, alpha=0.0)
    dense_hits = dense.search("неопределенность", top_k=3)
    assert dense_hits[0][0].doc == "0002"


def test_retrieve_chunks_tool_contract() -> None:
    retriever = HybridRetriever.from_cleaned_markdown  # проверяем наличие фабрики
    assert callable(retriever)
    chunks = chunk_markdown(SAMPLE_CLEANED_MD, chunk_size=300, overlap=50)
    tool = RetrieveChunksTool(HybridRetriever(chunks), default_top_k=2, max_top_k=10)
    schema = tool.schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "retrieve_chunks"
    assert "query" in schema["function"]["parameters"]["required"]

    result = tool.call({"query": "эллипс фокусы", "top_k": 2})
    assert result["tool"] == "retrieve_chunks"
    assert result["retriever"] == "bm25"
    assert 1 <= len(result["items"]) <= 2
    item = result["items"][0]
    assert {"chunk_id", "doc", "section", "score", "text"} <= set(item)
    assert item["doc"] == "0005"

    clamped = tool.call({"query": "эллипс", "top_k": 100})
    assert clamped["limit"] == 10

    error = tool.call({"query": "   "})
    assert "error" in error
    assert error["items"] == []


def test_fit_payload_respects_budget() -> None:
    payload = {
        "tool": "retrieve_chunks",
        "query": "эллипс",
        "items": [{"i": i, "text": "x" * 100} for i in range(10)],
    }
    fitted, text = fit_payload(payload, 10_000)
    assert len(text) <= 10_000
    assert fitted["truncated"] is False
    assert len(fitted["items"]) == 10
    assert json.loads(text) == fitted

    fitted_small, text_small = fit_payload(payload, 500)
    assert len(text_small) <= 500
    assert fitted_small["truncated"] is True
    assert fitted_small["omitted_items"] == 10 - len(fitted_small["items"])
    assert json.loads(text_small)["items"] == fitted_small["items"]

    minimal, minimal_text = fit_payload(payload, 30)
    assert len(minimal_text) <= 30
    assert json.loads(minimal_text) == minimal

    empty, empty_text = fit_payload(payload, 0)
    assert empty == {} and empty_text == ""
