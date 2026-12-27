"""Shared fixtures. Tests never touch the network, Groq, Supabase or a real Redis."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

import tools.registry as tools_registry
from governance.guardrails import safety
from orchestration import graph as graph_module
from orchestration.graph import GraphRuntime, open_runtime
from tests.fakes import Behavior, make_chat_factory, make_stub_registry

API_KEY = "key-employee-1"
REVIEWER_KEY = "key-reviewer-1"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Deterministic environment: no external services, known keys, fresh guardrail rules."""
    for var in ("REDIS_URL", "SUPABASE_DB_URL", "LANGGRAPH_AES_KEY", "SCHEDULED_JOBS", "APP_ENV"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("API_KEYS", f"portal:{API_KEY},other-secret")
    monkeypatch.setenv("REVIEWER_API_KEYS", f"alice:{REVIEWER_KEY}")
    monkeypatch.setenv("INBOUND_WEBHOOK_SECRET", "whsec")
    monkeypatch.setenv("IT_TICKET_WEBHOOK_URL", "https://tickets.invalid/hook")
    monkeypatch.setenv("IT_TICKET_WEBHOOK_SECRET", "test-secret")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    safety.reload_rules()
    yield
    safety.reload_rules()


@pytest.fixture
def behavior() -> Behavior:
    return Behavior()


@pytest.fixture
def stubbed(behavior: Behavior, monkeypatch: pytest.MonkeyPatch) -> Behavior:
    """Agents get stub tools (real names/owners) and the ticket webhook is recorded."""
    registry = make_stub_registry(behavior)
    monkeypatch.setattr(tools_registry, "get_registry", lambda: registry)

    async def fake_webhook(payload: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        behavior.webhook_calls.append(payload)
        return {"status_code": 201, "data": {"ticket_id": "INC-1"}}

    monkeypatch.setattr(graph_module, "_post_ticket_webhook", fake_webhook)
    return behavior


@pytest.fixture
async def runtime(stubbed: Behavior) -> AsyncIterator[GraphRuntime]:
    async with open_runtime(
        allow_memory_checkpointer=True, chat_factory=make_chat_factory(stubbed)
    ) as rt:
        yield rt
