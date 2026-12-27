"""Step-by-step test of the document search (no LLM, no API).

    uv run --env-file .env python scripts_check_rag.py

The first run is SLOW on low-memory machines (importing torch can take minutes). If it freezes
for 15 minutes it prints the stack of every thread and exits: send me that output.
"""

import asyncio
import faulthandler
import os
import time

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
faulthandler.dump_traceback_later(900, exit=True)  # safety net: 15 minutes

from orchestration.aio import run_async  # noqa: E402
from tools.definitions import rag_tool as rag  # noqa: E402

QUERY = "What is the vacation carry-over policy?"


async def step(name: str, awaitable, limit: float = 60.0):
    started = time.time()
    print(f"... {name}", flush=True)
    try:
        async with asyncio.timeout(limit):
            result = await awaitable
    except Exception as exc:
        print(
            f"FAIL {name} after {time.time() - started:.1f}s: {type(exc).__name__}: "
            f"{str(exc)[:300]}",
            flush=True,
        )
        return None
    print(f"OK   {name} ({time.time() - started:.1f}s)", flush=True)
    return result


async def main() -> None:
    await step(
        "load models (first import of torch is slow on a low-memory PC: please wait)",
        asyncio.to_thread(rag.preload_models),
        limit=840,
    )
    docs = await step("dense search (query embedding + pgvector)", rag._dense_search(QUERY, 5))
    print("     ->", len(docs or []), "passages")
    corpus = await step("load corpus for BM25 (read-only role)", rag._load_corpus())
    print("     ->", len(corpus or []), "chunks")
    await step("load reranker model", asyncio.to_thread(rag.get_reranker), limit=80)
    hits = await step("hybrid_search (full pipeline)", rag.hybrid_search(QUERY, 3))
    for h in hits or []:
        print("     *", getattr(h, "source", "?"), "|", str(getattr(h, "content", ""))[:70])
    faulthandler.cancel_dump_traceback_later()


run_async(main())