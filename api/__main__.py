"""Run the API without uvicorn's CLI: ``python -m api`` (works on Windows with psycopg).

uvicorn's CLI picks Windows' ProactorEventLoop unless ``--reload`` is used, and psycopg's async
mode cannot run on it. For development with auto-reload, ``uvicorn api.main:app --reload`` is fine.
"""

from __future__ import annotations

import os

import uvicorn

from orchestration.aio import run_async


def main() -> None:
    config = uvicorn.Config(
        "api.main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        proxy_headers=True,
        server_header=False,
    )
    run_async(uvicorn.Server(config).serve())


if __name__ == "__main__":
    main()