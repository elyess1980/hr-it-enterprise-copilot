"""HR policy RAG tool (owned by the Retrieval Agent).

Pipeline: dense search (pgvector) + sparse search (BM25) -> Reciprocal Rank Fusion ->
cross-encoder reranking. Every stage degrades gracefully: if one retriever or the reranker
fails, the tool keeps working with what is left.

Heavy dependencies (sentence-transformers, rank-bm25, langchain-postgres) are imported lazily
so that importing this module stays cheap.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import psycopg
import structlog
from langchain_core.documents import Document
from langchain_core.tools import tool
from psycopg.rows import dict_row

from governance.guardrails.safety import screen_untrusted_documents

if TYPE_CHECKING:
    from langchain_postgres import PGVector
    from rank_bm25 import BM25Okapi

log = structlog.get_logger(__name__)
# A down or unreachable database must fail fast, not hang: libpq reads this variable for every
# psycopg / SQLAlchemy connection made by this process.
os.environ.setdefault("PGCONNECT_TIMEOUT", "10")


# Shared with tools/ingestion_pipeline.py so that ingestion and search always agree.
COLLECTION_NAME = os.getenv("RAG_COLLECTION", "hr_policies")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# Set RERANK_ENABLED=false on low-memory machines: skips the second model (results then keep the
# dense+BM25 fusion order, which is slightly less precise but much lighter).
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() != "false"
# Fixed vector width: required for a typed pgvector column and therefore for the HNSW index
# created by tools/ingestion_pipeline.py. Must match EMBEDDING_MODEL (MiniLM = 384).
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

CANDIDATES_PER_RETRIEVER = 20
RRF_K = 60
BM25_CACHE_TTL_SECONDS = 300
MAX_QUERY_CHARS = 500
MAX_SNIPPET_CHARS = 1200
DEFAULT_TOP_K = 4
MAX_TOP_K = 8

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _doc_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ───────────────────────── Models & stores (lazy singletons) ─────────────────────────
@lru_cache(maxsize=1)
def get_embeddings() -> Any:
    """Sentence-transformers embeddings (also used by the ingestion pipeline)."""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def get_reranker() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL_NAME)


def _sqlalchemy_url() -> str:
    url = os.environ["SUPABASE_DB_URL"]
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


@lru_cache(maxsize=1)
def get_vector_store() -> PGVector:
    """pgvector store on Supabase (also used by the ingestion pipeline)."""
    from langchain_postgres import PGVector

    return PGVector(
        embeddings=get_embeddings(),
        collection_name=COLLECTION_NAME,
        embedding_length=EMBEDDING_DIM,
        connection=_sqlalchemy_url(),
        use_jsonb=True,
        async_mode=True,
    )


# ───────────────────────── Sparse index (BM25) ─────────────────────────
@dataclass
class _BM25Index:
    bm25: BM25Okapi
    docs: list[Document]
    built_at: float


_bm25_index: _BM25Index | None = None
_bm25_lock = asyncio.Lock()


def preload_models() -> None:
    """Load the embedding (and reranker) models now, so the first question is not slow."""
    get_embeddings()
    if RERANK_ENABLED:
        get_reranker()


def invalidate_bm25_cache() -> None:
    """Force a rebuild on next search (call after ingesting documents)."""
    global _bm25_index
    _bm25_index = None


async def _load_corpus() -> list[Document]:
    query = """
        SELECT e.document AS content, e.cmetadata AS metadata
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON c.uuid = e.collection_id
        WHERE c.name = %s
    """
    async with await psycopg.AsyncConnection.connect(
        os.environ["SUPABASE_DB_URL"],
        row_factory=dict_row,
        autocommit=True,
        prepare_threshold=None,
    ) as conn:
        cur = await conn.execute(query, (COLLECTION_NAME,))  # type: ignore[arg-type]
        rows = await cur.fetchall()
    return [Document(page_content=r["content"], metadata=r["metadata"] or {}) for r in rows]


async def _get_bm25_index() -> _BM25Index | None:
    global _bm25_index
    async with _bm25_lock:
        fresh = (
            _bm25_index is not None
            and time.monotonic() - _bm25_index.built_at < BM25_CACHE_TTL_SECONDS
        )
        if fresh:
            return _bm25_index

        from rank_bm25 import BM25Okapi

        docs = [d for d in await _load_corpus() if _tokenize(d.page_content)]
        if not docs:
            _bm25_index = None
            return None
        tokenized = [_tokenize(d.page_content) for d in docs]
        bm25 = await asyncio.to_thread(BM25Okapi, tokenized)
        _bm25_index = _BM25Index(bm25=bm25, docs=docs, built_at=time.monotonic())
        log.info("rag.bm25_built", documents=len(docs))
        return _bm25_index


# ───────────────────────── Retrieval stages ─────────────────────────
async def _dense_search(query: str, k: int) -> list[Document]:
    vector = await asyncio.to_thread(get_embeddings().embed_query, query)
    pairs = await get_vector_store().asimilarity_search_with_score_by_vector(vector, k=k)
    return [doc for doc, _score in pairs]


async def _bm25_search(query: str, k: int) -> list[Document]:
    index = await _get_bm25_index()
    tokens = _tokenize(query)
    if index is None or not tokens:
        return []
    scores = await asyncio.to_thread(index.bm25.get_scores, tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [index.docs[i] for i in ranked if scores[i] > 0]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Document]],
    *,
    limit: int,
    k: int = RRF_K,
) -> list[tuple[Document, float]]:
    """Merge several ranked lists; documents are identified by a hash of their content."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = _doc_key(doc.page_content)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)[:limit]
    return [(docs[key], scores[key]) for key in ordered]


async def _rerank(
    query: str,
    candidates: list[tuple[Document, float]],
    top_k: int,
) -> tuple[list[tuple[Document, float]], bool]:
    """Cross-encoder rerank. Returns ``(results, reranked)``; falls back to fusion order."""
    if not candidates:
        return [], False
    if not RERANK_ENABLED:
        return candidates[:top_k], False
    try:
        model = await asyncio.to_thread(get_reranker)
        pairs = [(query, doc.page_content) for doc, _ in candidates]
        raw_scores = await asyncio.to_thread(model.predict, pairs)
        ranked = sorted(
            zip(candidates, raw_scores, strict=True), key=lambda item: float(item[1]), reverse=True
        )
        return [(doc, float(score)) for (doc, _), score in ranked[:top_k]], True
    except Exception:
        log.warning("rag.rerank_failed_using_fusion_order", exc_info=True)
        return candidates[:top_k], False


@dataclass(frozen=True)
class RetrievedChunk:
    content: str
    source: str
    section: str | None
    score: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "section": self.section,
            "snippet": self.content[:MAX_SNIPPET_CHARS],
            "score": round(self.score, 4),
            "method": self.method,
        }


async def hybrid_search(query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    """Hybrid (dense + BM25) search with RRF fusion and cross-encoder reranking."""
    query = query.strip()[:MAX_QUERY_CHARS]
    if not query:
        return []
    top_k = max(1, min(top_k, MAX_TOP_K))

    dense, sparse = await asyncio.gather(
        _dense_search(query, CANDIDATES_PER_RETRIEVER),
        _bm25_search(query, CANDIDATES_PER_RETRIEVER),
        return_exceptions=True,
    )
    rankings: list[list[Document]] = []
    for name, result in (("dense", dense), ("bm25", sparse)):
        if isinstance(result, BaseException):
            log.warning("rag.retriever_failed", retriever=name, error=type(result).__name__)
        else:
            rankings.append(result)
    if not rankings:
        raise RuntimeError("Both retrievers failed")

    fused = reciprocal_rank_fusion(rankings, limit=CANDIDATES_PER_RETRIEVER)
    final, reranked = await _rerank(query, fused, top_k)
    method = "hybrid+rerank" if reranked else "hybrid"
    return [
        RetrievedChunk(
            content=doc.page_content,
            source=str(doc.metadata.get("source", "unknown")),
            section=doc.metadata.get("section"),
            score=score,
            method=method,
        )
        for doc, score in final
    ]


@tool
async def search_hr_policies(query: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Search the HR policy knowledge base (vacation, leave, benefits, remote work, expenses).

    Use short, neutral keyword queries without personal details.

    Args:
        query: What to look for, e.g. "vacation carry-over rules".
        top_k: Number of passages to return (1-8).
    """
    try:
        chunks = await hybrid_search(query, top_k)
    except Exception:
        log.exception("rag.search_failure")
        return {"error": "The HR policy search is temporarily unavailable.", "documents": []}
    # Retrieved text is untrusted: drop poisoned passages BEFORE the agent's LLM reads them.
    screened = screen_untrusted_documents([c.to_dict() for c in chunks])
    if not screened.docs:
        return {"documents": [], "count": 0, "note": "No usable policy passages found."}
    return {"documents": screened.docs, "count": len(screened.docs)}