"""Document ingestion for the HR policy knowledge base (feeds ``rag_tool.py``).

    parse -> normalize -> chunk -> screen (injection) -> embed (new chunks only) -> upsert

CLI (run from the project root):
    python -m tools.ingestion_pipeline setup
    python -m tools.ingestion_pipeline ingest ./policies --strategy markdown [--dry-run] [--prune]
    python -m tools.ingestion_pipeline list
    python -m tools.ingestion_pipeline delete "leave/leave_policy.md"

Design:
- Parsers: Markdown, text, HTML, PDF (pypdf), DOCX (stdlib zip/xml). No heavy extra dependency.
- Chunking strategies: ``markdown`` (header-aware, then size-bounded), ``recursive``, ``fixed``.
  Every chunk is prefixed with "<title> › <section>" so retrieval keeps its context.
- Safety: every chunk goes through the indirect-injection screen of governance/safety.py; a
  poisoned chunk is quarantined (never stored) and reported. PII is only *reported*: policy
  documents legitimately contain HR contact details, so they are not rewritten.
- Idempotent: chunk ids are deterministic, unchanged chunks are not re-embedded, and chunks
  that disappeared from a re-ingested file are deleted only AFTER the new ones are stored.
- Search setup: ``setup`` creates the pgvector extension, the tables, an HNSW index (cosine)
  and a source index. Sparse (BM25) search runs in-process over the stored chunks, which
  suits HR corpora of up to tens of thousands of chunks; beyond that, move it to Postgres FTS.
- The API process refreshes its BM25 index every few minutes (BM25_CACHE_TTL_SECONDS in
  rag_tool.py), so documents ingested by this CLI reach sparse search after at most that long.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import io
import json
import os
import re
import uuid
import zipfile
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol
from xml.etree import ElementTree

import structlog

from governance.guardrails.safety import normalize_text, redact_pii, screen_untrusted_documents
from orchestration.aio import run_async

log = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm", ".pdf", ".docx"})
MAX_FILE_BYTES = int(os.getenv("INGEST_MAX_FILE_MB", "20")) * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024
PII_SCAN_MAX_CHARS = 200_000
EMBED_BATCH_SIZE = 64
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
ID_NAMESPACE = uuid.UUID("6f1f7c3e-5a0e-4c53-9a58-0f0b1c1f6b11")

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]


class IngestionError(Exception):
    """A single file cannot be ingested (safe to show to an operator)."""


# ═════════════════════════ 1. Parsing ═════════════════════════
@dataclass(frozen=True)
class ParsedDocument:
    source_path: str  # relative, posix-style; the stable identity of the document
    title: str  # human label used in citations
    text: str
    fmt: str
    doc_hash: str  # sha256 of the raw bytes


def safe_label(text: str, *, fallback: str = "document", limit: int = 80) -> str:
    """Make untrusted text safe to show as a citation label inside prompts."""
    label = re.sub(r"[\[\]<>`{}\r\n\t]+", " ", normalize_text(text))
    label = re.sub(r"\s+", " ", label).strip()
    return label[:limit] or fallback


def _title_from_stem(path: str) -> str:
    stem = Path(path).stem.replace("_", " ").replace("-", " ")
    return safe_label(stem.title() if stem.islower() else stem, fallback="document")


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8-sig", errors="replace")


class _HTMLToMarkdown(HTMLParser):
    """Minimal HTML -> markdown-ish text (headings kept so header-aware chunking works)."""

    _SKIP = {"script", "style", "noscript", "template", "head"}
    _BLOCK = {"p", "div", "section", "article", "li", "tr", "ul", "ol", "table", "br"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n")
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def _parse_html(raw: bytes) -> str:
    parser = _HTMLToMarkdown()
    parser.feed(_decode(raw))
    return html.unescape("".join(parser.parts))


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _parse_docx(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise IngestionError("DOCX content is too large.")
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise IngestionError("Not a valid DOCX file.") from exc
    if b"<!DOCTYPE" in xml[:2048].upper() or b"<!ENTITY" in xml.upper():
        raise IngestionError("DOCX contains disallowed XML declarations.")
    try:
        root = ElementTree.fromstring(xml)  # noqa: S314  (DTD/entities rejected above)
    except ElementTree.ParseError as exc:
        raise IngestionError("DOCX XML is malformed.") from exc

    lines: list[str] = []
    for paragraph in root.iter(f"{_W}p"):
        style = paragraph.find(f"{_W}pPr/{_W}pStyle")
        style_id = (style.get(f"{_W}val") if style is not None else "") or ""
        heading = re.fullmatch(r"(?:Heading|Titre)(\d)", style_id)
        text = "".join(
            ("\t" if node.tag == f"{_W}tab" else node.text or "")
            for node in paragraph.iter()
            if node.tag in (f"{_W}t", f"{_W}tab")
        ).strip()
        if not text:
            continue
        lines.append(f"{'#' * min(int(heading.group(1)), 3)} {text}" if heading else text)
    return "\n\n".join(lines)


def _parse_pdf(raw: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise IngestionError("PDF is encrypted.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise IngestionError(f"PDF has more than {MAX_PDF_PAGES} pages.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except PyPdfError as exc:
        raise IngestionError("PDF could not be read.") from exc
    text = "\n\n".join(p for p in pages if p)
    if not text:
        raise IngestionError("PDF has no extractable text (scanned document? run OCR first).")
    return text


def _first_h1(text: str) -> str | None:
    match = re.search(r"^#\s+(.+?)\s*#*\s*$", text, flags=re.MULTILINE)
    return match.group(1) if match else None


def _clean(text: str) -> str:
    text = normalize_text(text).replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_file(raw: bytes, source_path: str) -> ParsedDocument:
    """Parse raw bytes of a supported file into clean text plus a citation title."""
    ext = Path(source_path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(f"Unsupported file type '{ext}'.")
    if len(raw) > MAX_FILE_BYTES:
        raise IngestionError("File is too large.")

    if ext == ".pdf":
        text, fmt = _parse_pdf(raw), "pdf"
    elif ext == ".docx":
        text, fmt = _parse_docx(raw), "docx"
    elif ext in (".html", ".htm"):
        text, fmt = _parse_html(raw), "html"
    else:
        text, fmt = _decode(raw), "markdown" if ext in (".md", ".markdown") else "text"

    text = _clean(text)
    if not text:
        raise IngestionError("File has no text content.")
    title = safe_label(_first_h1(text) or "", fallback="") or _title_from_stem(source_path)
    return ParsedDocument(
        source_path=source_path,
        title=title,
        text=text,
        fmt=fmt,
        doc_hash=hashlib.sha256(raw).hexdigest(),
    )


# ═════════════════════════ 2. Chunking ═════════════════════════
class ChunkStrategy(StrEnum):
    MARKDOWN = "markdown"  # split on headings, then by size; keeps section names
    RECURSIVE = "recursive"  # paragraph -> line -> sentence -> word boundaries
    FIXED = "fixed"  # fixed-size windows with overlap (baseline)


@dataclass(frozen=True)
class ChunkConfig:
    strategy: ChunkStrategy = ChunkStrategy.MARKDOWN
    chunk_size: int = 1000
    chunk_overlap: int = 150
    min_chunk_chars: int = 40

    def __post_init__(self) -> None:
        if self.chunk_size < 200:
            raise ValueError("chunk_size must be at least 200 characters")
        if not 0 <= self.chunk_overlap < self.chunk_size // 2:
            raise ValueError("chunk_overlap must be >= 0 and less than half of chunk_size")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str  # what is embedded and stored (prefixed with title and section)
    section: str | None


def _recursive_split(text: str, size: int, overlap: int) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text)


def _fixed_split(text: str, size: int, overlap: int) -> list[str]:
    step = size - overlap
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


def _sections(doc: ParsedDocument) -> list[tuple[str | None, str]]:
    """(section path, body) pairs from markdown headings; one pair if there are none."""
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=True
    )
    result: list[tuple[str | None, str]] = []
    for part in splitter.split_text(doc.text):
        parts = [part.metadata[k] for k in ("h1", "h2", "h3") if k in part.metadata]
        if parts and safe_label(parts[0]) == doc.title:
            parts = parts[1:]
        section = safe_label(" > ".join(parts), fallback="") or None
        body = part.page_content.strip()
        if body:
            result.append((section, body))
    return result


def chunk_document(doc: ParsedDocument, config: ChunkConfig) -> list[Chunk]:
    """Split a document into context-prefixed chunks."""
    size, overlap = config.chunk_size, config.chunk_overlap
    pieces: list[tuple[str | None, str]]
    if config.strategy is ChunkStrategy.MARKDOWN:
        pieces = [
            (section, piece)
            for section, body in _sections(doc)
            for piece in _recursive_split(body, size, overlap)
        ]
    elif config.strategy is ChunkStrategy.RECURSIVE:
        pieces = [(None, p) for p in _recursive_split(doc.text, size, overlap)]
    else:
        pieces = [(None, p) for p in _fixed_split(doc.text, size, overlap)]

    pieces = [(s, p.strip()) for s, p in pieces if p.strip()]
    if len(pieces) > 1:  # drop fragments (e.g. a lone heading) unless the doc is tiny
        pieces = [(s, p) for s, p in pieces if len(p) >= config.min_chunk_chars]

    chunks: list[Chunk] = []
    for index, (section, body) in enumerate(pieces):
        header = f"{doc.title} › {section}" if section else doc.title
        chunks.append(Chunk(index=index, text=f"{header}\n{body}", section=section))
    return chunks


# ═════════════════════════ 3. Preparation: safety, ids, metadata ═════════════════════════
@dataclass(frozen=True)
class PreparedChunk:
    id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Quarantined:
    chunk_index: int
    rules: list[str]


def chunk_id(collection: str, doc: ParsedDocument, text: str) -> str:
    """Deterministic id: same document identity + label + text -> same id (idempotent)."""
    digest = hashlib.sha256(
        f"{collection}\x00{doc.source_path}\x00{doc.title}\x00{text}".encode()
    ).hexdigest()
    return str(uuid.uuid5(ID_NAMESPACE, digest))


def prepare_chunks(
    doc: ParsedDocument, chunks: Sequence[Chunk], *, collection: str, strategy: str
) -> tuple[list[PreparedChunk], list[Quarantined], int]:
    """Screen chunks, drop duplicates, attach metadata. Returns (kept, quarantined, dup_count)."""
    kept: list[PreparedChunk] = []
    quarantined: list[Quarantined] = []
    seen: set[str] = set()
    duplicates = 0
    ingested_at = datetime.now(UTC).isoformat(timespec="seconds")

    for chunk in chunks:
        screened = screen_untrusted_documents([{"source": doc.source_path, "snippet": chunk.text}])
        if screened.violations or screened.dropped:
            quarantined.append(Quarantined(chunk.index, screened.violations))
            continue
        cid = chunk_id(collection, doc, chunk.text)
        if cid in seen:
            duplicates += 1
            continue
        seen.add(cid)
        kept.append(
            PreparedChunk(
                id=cid,
                text=chunk.text,
                metadata={
                    "source": doc.title,
                    "source_path": doc.source_path,
                    "section": chunk.section,
                    "chunk_index": chunk.index,
                    "chunk_strategy": strategy,
                    "format": doc.fmt,
                    "doc_hash": doc.doc_hash,
                    "ingested_at": ingested_at,
                },
            )
        )
    return kept, quarantined, duplicates


# ═════════════════════════ 4. Storage ═════════════════════════
class PolicyStore(Protocol):
    """What the pipeline needs from a store (Postgres in production, memory in tests)."""

    async def ensure_ready(self) -> None: ...
    async def existing_ids(self, source_path: str) -> set[str]: ...
    async def upsert(
        self, chunks: Sequence[PreparedChunk], embeddings: list[list[float]]
    ) -> None: ...
    async def delete_ids(self, ids: Collection[str]) -> int: ...
    async def list_sources(self) -> dict[str, int]: ...


class PgVectorPolicyStore:
    """Supabase (Postgres + pgvector) store using the tables managed by langchain-postgres.

    NOTE: written against langchain-postgres' documented schema (``langchain_pg_collection``,
    ``langchain_pg_embedding``) and checked against its source, but not exercised against a
    live database in the development sandbox: run ``setup`` and a small ``ingest`` first.
    """

    def __init__(self, dsn: str | None = None, collection: str | None = None) -> None:
        from tools.definitions.rag_tool import COLLECTION_NAME

        self._dsn = dsn or os.environ["SUPABASE_DB_URL"]
        self.collection = collection or COLLECTION_NAME
        self._ready = False

    def _connect(self) -> Any:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.AsyncConnection.connect(
            self._dsn, row_factory=dict_row, autocommit=True, prepare_threshold=None
        )

    async def ensure_ready(self) -> None:
        if self._ready:
            return
        from tools.definitions.rag_tool import get_vector_store

        store = get_vector_store()
        await store.acreate_vector_extension()
        await store.acreate_tables_if_not_exists()
        await store.acreate_collection()
        self._ready = True

    async def existing_ids(self, source_path: str) -> set[str]:
        query = (
            "SELECT e.id::text AS id FROM langchain_pg_embedding e "
            "JOIN langchain_pg_collection c ON c.uuid = e.collection_id "
            "WHERE c.name = %s AND e.cmetadata->>'source_path' = %s"
        )
        async with await self._connect() as conn:
            cur = await conn.execute(query, (self.collection, source_path))
            return {row["id"] for row in await cur.fetchall()}

    async def upsert(self, chunks: Sequence[PreparedChunk], embeddings: list[list[float]]) -> None:
        from tools.definitions.rag_tool import get_vector_store

        await get_vector_store().aadd_embeddings(
            texts=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[c.metadata for c in chunks],
            ids=[c.id for c in chunks],
        )

    async def delete_ids(self, ids: Collection[str]) -> int:
        if not ids:
            return 0
        query = (
            "DELETE FROM langchain_pg_embedding e USING langchain_pg_collection c "
            "WHERE c.uuid = e.collection_id AND c.name = %s AND e.id = ANY(%s)"
        )
        async with await self._connect() as conn:
            cur = await conn.execute(query, (self.collection, list(ids)))
            return cur.rowcount

    async def list_sources(self) -> dict[str, int]:
        query = (
            "SELECT e.cmetadata->>'source_path' AS source_path, count(*) AS chunks "
            "FROM langchain_pg_embedding e "
            "JOIN langchain_pg_collection c ON c.uuid = e.collection_id "
            "WHERE c.name = %s GROUP BY 1 ORDER BY 1"
        )
        async with await self._connect() as conn:
            cur = await conn.execute(query, (self.collection,))
            return {str(r["source_path"]): int(r["chunks"]) for r in await cur.fetchall()}

    async def setup_hybrid_search(self) -> list[str]:
        """Create extension, tables and indexes. Returns one status line per step."""
        steps: list[str] = []
        try:
            await self.ensure_ready()
            steps.append("ok: pgvector extension, tables and collection")
        except Exception as exc:
            return [f"failed: extension/tables ({type(exc).__name__}: {exc})"]

        statements = {
            "HNSW vector index (cosine)": (
                "CREATE INDEX IF NOT EXISTS ix_policy_embedding_hnsw ON langchain_pg_embedding "
                "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
            ),
            "source_path index": (
                "CREATE INDEX IF NOT EXISTS ix_policy_source_path ON langchain_pg_embedding "
                "((cmetadata->>'source_path'))"
            ),
        }
        async with await self._connect() as conn:
            for label, statement in statements.items():
                try:
                    await conn.execute(statement)  # type: ignore[arg-type]
                    steps.append(f"ok: {label}")
                except Exception as exc:
                    steps.append(f"failed: {label} ({type(exc).__name__}: {str(exc)[:120]})")
        return steps


# ═════════════════════════ 5. Pipeline ═════════════════════════
@dataclass
class FileReport:
    source_path: str
    status: str = "pending"  # ingested | unchanged | failed | skipped | dry-run
    chunks_total: int = 0
    chunks_new: int = 0
    chunks_removed: int = 0
    duplicates: int = 0
    quarantined: list[Quarantined] = field(default_factory=list)
    pii_found: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass
class IngestionReport:
    files: list[FileReport] = field(default_factory=list)
    pruned_sources: list[str] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return sum(1 for f in self.files if f.status == "failed")

    @property
    def quarantined_chunks(self) -> int:
        return sum(len(f.quarantined) for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": [asdict(f) for f in self.files],
            "pruned_sources": self.pruned_sources,
            "summary": {
                "files": len(self.files),
                "failed": self.failed,
                "quarantined_chunks": self.quarantined_chunks,
                "chunks_new": sum(f.chunks_new for f in self.files),
                "chunks_removed": sum(f.chunks_removed for f in self.files),
            },
        }


async def _default_embed(texts: list[str]) -> list[list[float]]:
    from tools.definitions.rag_tool import get_embeddings

    model = get_embeddings()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        vectors += await asyncio.to_thread(model.embed_documents, batch)
    return vectors


def _invalidate_bm25() -> None:
    from tools.definitions.rag_tool import invalidate_bm25_cache

    invalidate_bm25_cache()


def discover_files(path: Path) -> tuple[Path, list[Path], list[Path]]:
    """Return (root, supported files, skipped paths). Symlinks and hidden entries are skipped."""
    path = path.resolve() if not path.is_symlink() else path
    if path.is_file():
        return path.parent, ([path] if path.suffix.lower() in SUPPORTED_EXTENSIONS else []), []
    if not path.is_dir():
        raise FileNotFoundError(f"Path not found: {path}")
    files: list[Path] = []
    skipped: list[Path] = []
    for candidate in sorted(path.rglob("*")):
        rel_parts = candidate.relative_to(path).parts
        if any(part.startswith(".") for part in rel_parts) or candidate.is_dir():
            continue
        if candidate.is_symlink() or candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
            skipped.append(candidate)
            continue
        files.append(candidate)
    return path, files, skipped


class IngestionPipeline:
    def __init__(
        self,
        store: PolicyStore | None,
        *,
        embed: EmbedFn | None = None,
        config: ChunkConfig | None = None,
        collection: str | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        if collection is None:
            from tools.definitions.rag_tool import COLLECTION_NAME

            collection = COLLECTION_NAME
        self.store = store
        self.embed = embed or _default_embed
        self.config = config or ChunkConfig()
        self.collection = collection
        self._on_change = on_change or _invalidate_bm25

    async def ingest_path(
        self, path: Path, *, dry_run: bool = False, prune: bool = False
    ) -> IngestionReport:
        root, files, skipped = discover_files(path)
        report = IngestionReport()
        report.files += [
            FileReport(_rel(root, p), status="skipped", error="unsupported type or symlink")
            for p in skipped
        ]
        if not dry_run:
            if self.store is None:
                raise RuntimeError("A store is required unless dry_run=True")
            await self.store.ensure_ready()

        for file in files:
            report.files.append(await self._ingest_file(root, file, dry_run=dry_run))

        if prune and not dry_run and self.store is not None:
            try:
                await self._prune(root, files, report)
            except IngestionError as exc:
                report.files.append(FileReport("(prune)", status="failed", error=str(exc)))
        if not dry_run and any(f.chunks_new or f.chunks_removed for f in report.files):
            self._on_change()
        log.info("ingest.done", **report.to_dict()["summary"])
        return report

    async def _ingest_file(self, root: Path, file: Path, *, dry_run: bool) -> FileReport:
        rel = _rel(root, file)
        result = FileReport(rel)
        try:
            if (await asyncio.to_thread(file.stat)).st_size > MAX_FILE_BYTES:
                raise IngestionError("File is too large.")
            raw = await asyncio.to_thread(file.read_bytes)
            doc = await asyncio.to_thread(parse_file, raw, rel)
            chunks = await asyncio.to_thread(chunk_document, doc, self.config)
            kept, quarantined, duplicates = prepare_chunks(
                doc, chunks, collection=self.collection, strategy=self.config.strategy.value
            )
            result.quarantined, result.duplicates, result.chunks_total = (
                quarantined,
                duplicates,
                len(kept),
            )
            result.pii_found = await asyncio.to_thread(_scan_pii, doc.text)
            if not kept:
                raise IngestionError(
                    "No usable chunks (all quarantined or empty); existing content left untouched."
                )
            if dry_run:
                result.status, result.chunks_new = "dry-run", len(kept)
                return result
            await self._store_chunks(rel, kept, result)
        except IngestionError as exc:
            result.status, result.error = "failed", str(exc)
        except Exception as exc:
            log.exception("ingest.file_failed", source_path=rel)
            result.status, result.error = "failed", f"Unexpected error ({type(exc).__name__})."
        return result

    async def _store_chunks(self, rel: str, kept: list[PreparedChunk], result: FileReport) -> None:
        assert self.store is not None
        existing = await self.store.existing_ids(rel)
        new = [c for c in kept if c.id not in existing]
        if new:
            vectors = await self.embed([c.text for c in new])
            if len(vectors) != len(new) or any(len(v) != EMBEDDING_DIM for v in vectors):
                raise IngestionError(
                    f"Embeddings must be {EMBEDDING_DIM}-dimensional "
                    "(check EMBEDDING_DIM and EMBEDDING_MODEL)."
                )
            await self.store.upsert(new, vectors)
        # Stale chunks are removed only after the new ones are safely stored.
        stale = existing - {c.id for c in kept}
        removed = await self.store.delete_ids(stale) if stale else 0
        result.chunks_new, result.chunks_removed = len(new), removed
        result.status = "ingested" if new or removed else "unchanged"

    async def _prune(self, root: Path, files: list[Path], report: IngestionReport) -> None:
        assert self.store is not None
        if not files:
            raise IngestionError("Refusing to prune: no supported files were found.")
        present = {_rel(root, f) for f in files}
        for source_path in sorted(set(await self.store.list_sources()) - present):
            ids = await self.store.existing_ids(source_path)
            await self.store.delete_ids(ids)
            report.pruned_sources.append(source_path)

    async def delete_source(self, source_path: str) -> int:
        if self.store is None:
            raise RuntimeError("A store is required")
        removed = await self.store.delete_ids(await self.store.existing_ids(source_path))
        if removed:
            self._on_change()
        return removed


def _rel(root: Path, file: Path) -> str:
    return file.relative_to(root).as_posix()


def _scan_pii(text: str) -> dict[str, int]:
    """Count PII found in a document (reported only; policy text is never rewritten)."""
    return dict(redact_pii(text[:PII_SCAN_MAX_CHARS]).counts)


# ═════════════════════════ 6. CLI ═════════════════════════
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.ingestion_pipeline", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="create pgvector extension, tables and search indexes")
    sub.add_parser("list", help="list ingested sources and chunk counts")
    ingest = sub.add_parser("ingest", help="ingest a file or folder")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--strategy", choices=[s.value for s in ChunkStrategy], default="markdown")
    ingest.add_argument("--chunk-size", type=int, default=1000)
    ingest.add_argument("--chunk-overlap", type=int, default=150)
    ingest.add_argument("--dry-run", action="store_true", help="parse, chunk and screen only")
    ingest.add_argument(
        "--prune", action="store_true", help="delete sources missing from the folder"
    )
    ingest.add_argument("--report", type=Path, help="write the JSON report to this file")
    delete = sub.add_parser("delete", help="delete one source (its relative path)")
    delete.add_argument("source_path")
    return parser


async def _run(args: argparse.Namespace) -> int:
    if args.command == "ingest" and args.dry_run:
        store: PolicyStore | None = None
    else:
        store = PgVectorPolicyStore()

    if args.command == "setup":
        assert isinstance(store, PgVectorPolicyStore)
        steps = await store.setup_hybrid_search()
        print("\n".join(steps))
        return 1 if any(s.startswith("failed") for s in steps) else 0
    if args.command == "list":
        assert store is not None
        await store.ensure_ready()
        for source_path, count in (await store.list_sources()).items():
            print(f"{count:5d}  {source_path}")
        return 0
    if args.command == "delete":
        removed = await IngestionPipeline(store).delete_source(args.source_path)
        print(f"removed {removed} chunks")
        return 0 if removed else 1

    config = ChunkConfig(ChunkStrategy(args.strategy), args.chunk_size, args.chunk_overlap)
    report = await IngestionPipeline(store, config=config).ingest_path(
        args.path, dry_run=args.dry_run, prune=args.prune
    )
    payload = report.to_dict()
    if args.report:
        args.report.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    for f in report.files:
        extra = f" - {f.error}" if f.error else ""
        flags = f" quarantined={len(f.quarantined)}" if f.quarantined else ""
        pii = f" pii={f.pii_found}" if f.pii_found else ""
        print(
            f"{f.status:9s} {f.source_path} (+{f.chunks_new}/-{f.chunks_removed}, "
            f"{f.chunks_total} chunks){flags}{pii}{extra}"
        )
    print(json.dumps(payload["summary"]))
    return 1 if report.failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    return run_async(_run(_build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())