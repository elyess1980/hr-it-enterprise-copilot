"""Event-loop helper: psycopg's async mode cannot run on Windows' default ProactorEventLoop."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Coroutine
from typing import Any

# A down or unreachable database must fail fast, not hang: libpq reads this variable for every
# psycopg / SQLAlchemy connection made by this process.
os.environ.setdefault("PGCONNECT_TIMEOUT", "10")


def run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """Like ``asyncio.run`` but uses the SelectorEventLoop on Windows (works on Python 3.11+)."""
    if sys.platform != "win32":
        return asyncio.run(coro)
    loop = asyncio.SelectorEventLoop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        asyncio.set_event_loop(None)
        loop.close()