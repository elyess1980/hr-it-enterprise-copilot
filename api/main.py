"""FastAPI application factory.  Run: ``uv run uvicorn api.main:app``.

(Not in the original folder tree, but the README/CLAUDE.md commands and the routes need it.)
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import structlog
from fastapi import FastAPI, Request

from api.middleware.auth import KeyRegistry, RateLimiter
from api.routes.chat import router as chat_router
from api.routes.webhooks import build_scheduler
from api.routes.webhooks import router as webhooks_router
from api.schemas.request_models import HealthResponse
from governance.guardrails.safety import warm_up as warm_up_guardrails
from orchestration.graph import GraphRuntime, open_runtime
from tools.definitions.sql_tool import close_sql_pool

log = structlog.get_logger(__name__)
# A down or unreachable database must fail fast, not hang: libpq reads this variable for every
# psycopg / SQLAlchemy connection made by this process.
os.environ.setdefault("PGCONNECT_TIMEOUT", "10")


RuntimeFactory = Callable[[], AbstractAsyncContextManager[GraphRuntime]]


def create_app(*, runtime_factory: RuntimeFactory | None = None) -> FastAPI:
    """Build the app. ``runtime_factory`` lets tests inject a runtime with fake models."""
    env = os.getenv("APP_ENV", "development").lower()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())

    def default_factory() -> AbstractAsyncContextManager[GraphRuntime]:
        # Development may fall back to an in-memory checkpointer; production never does.
        return open_runtime(allow_memory_checkpointer=env == "development")

    factory = runtime_factory or default_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if runtime_factory is None:  # real startup (tests inject a factory and skip this)
            await asyncio.to_thread(warm_up_guardrails)
            if os.getenv("PRELOAD_MODELS", "false").lower() == "true":
                from tools.definitions.rag_tool import preload_models

                await asyncio.to_thread(preload_models)
        async with factory() as runtime:
            app.state.runtime = runtime
            scheduler = build_scheduler(runtime)
            if scheduler is not None:
                scheduler.start()
            log.info("app.started", env=env, scheduler=scheduler is not None)
            try:
                yield
            finally:
                if scheduler is not None:
                    scheduler.shutdown(wait=False)
                await close_sql_pool()
                app.state.runtime = None

    production = env == "production"
    app = FastAPI(
        title="HR-IT-Enterprise-Copilot",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if production else "/docs",
        redoc_url=None,
        openapi_url=None if production else "/openapi.json",
    )
    app.state.runtime = None
    app.state.auth = KeyRegistry.from_env()
    app.state.rate_limiter = RateLimiter(
        int(os.getenv("RATE_LIMIT_PER_MINUTE", "30")),
        lambda: getattr(app.state.runtime, "redis", None),
    )

    app.include_router(chat_router)
    app.include_router(webhooks_router)

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health(request: Request) -> HealthResponse:
        """Liveness/readiness for containers. Unauthenticated; exposes booleans only."""
        runtime: GraphRuntime | None = request.app.state.runtime
        deps = {"graph": runtime is not None}
        if runtime is not None and runtime.redis is not None:
            try:
                await runtime.redis.ping()
                deps["redis"] = True
            except Exception:
                deps["redis"] = False
        return HealthResponse(status="ok" if all(deps.values()) else "degraded", dependencies=deps)

    return app


app = create_app()