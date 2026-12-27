"""LangGraph assembly for the HR-IT Copilot (Supervisor pattern).

This module owns the *infrastructure and wiring*:

- ``ModelRouter``       Groq primary model with automatic fallback to a secondary model.
- ``RedisPromptCache``  Redis-backed LLM response cache (best effort, never fatal).
- ``SessionStore``      Active session status in Redis (TTL).
- ``open_checkpointer`` Supabase/Postgres ``AsyncPostgresSaver``, encrypted at rest.
- ``build_graph``       Nodes, edges and the HITL gate (``interrupt_before=["approval_gate"]``).
- ``GraphRuntime``      The only entry point API code should use (run / stream / resume).

Contract with the modules delivered in the next step (imported lazily in ``build_graph``):

- ``agents.orchestrator.agent.make_supervisor_node(router) -> node``
- ``agents.specialists.retrieval_agent.agent.make_retrieval_node(router) -> node``
- ``agents.specialists.code_agent.agent.make_code_node(router) -> node``
  A node is ``async (state, config) -> partial AgentState``. Specialists run their own tool
  loop and write results to state fields (``retrieved_docs``, ``sql_result``); they append
  to ``agent_trace`` and only add clean HumanMessage/AIMessage items to ``messages``.
- ``orchestration.router``: ``route_after_input_guard``, ``route_from_supervisor``,
  ``route_after_automation``, ``route_after_approval`` (each returns a node name).

Security notes:
- The runtime redacts PII BEFORE the graph starts, so the raw message never enters graph
  input, LangSmith traces or checkpoints. The ``input_guard`` node re-checks defensively.
- Checkpoints hold the placeholder map (real PII). They are encrypted with
  ``LANGGRAPH_AES_KEY`` (mandatory when APP_ENV=production).
- Only supervisor/retrieval calls may be cached: they contain no employee-specific data.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import httpx
import structlog
from langchain_core.caches import BaseCache
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, Generation
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, field_validator
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from governance.guardrails.safety import (
    acheck_input,
    check_output,
    rehydrate,
    requires_human_approval,
    screen_untrusted_documents,
    tidy_answer,
)
from orchestration.state import AgentState, TicketInfo, initial_state
from prompts.library.specialists_prompts import AUTOMATION_AGENT_PROMPT
from prompts.library.supervisor_prompt import FINAL_ANSWER_PROMPT

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph
    from redis.asyncio import Redis

log = structlog.get_logger(__name__)

HITL_NODE = "approval_gate"
RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "25"))
LLM_UNAVAILABLE_MESSAGE = (
    "I'm having trouble reaching the assistant right now. Please try again in a few minutes, "
    "or contact HR or the IT service desk."
)


# ═════════════════════════ 1. Model routing with fallback ═════════════════════════
class FallbackProbe(AsyncCallbackHandler):
    """Per-request callback that notes when a model call failed (i.e. fallback was tried).

    Attached to the run config, so it follows every nested LLM call in the graph.
    """

    raise_error = False
    run_inline = True

    def __init__(self) -> None:
        self.fallback_triggered = False

    async def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self.fallback_triggered = True
        log.warning(
            "llm.model_call_failed",
            error=type(error).__name__,
            status=getattr(error, "status_code", None),
            detail=str(error)[:300],  # provider error text (e.g. "model not found"), truncated
        )


def _fallback_triggered(config: RunnableConfig) -> bool:
    callbacks = config.get("callbacks")
    handlers = getattr(callbacks, "handlers", callbacks) or []
    return any(getattr(h, "fallback_triggered", False) for h in handlers)


ChatFactory = Callable[[str, "BaseCache | bool | None"], BaseChatModel]


def _groq_factory(*, temperature: float, timeout: float, max_retries: int) -> ChatFactory:
    def make(model_name: str, cache: BaseCache | bool | None) -> BaseChatModel:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_name,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            cache=cache,
        )

    return make


class ModelRouter:
    """Builds Runnables that try the primary Groq model, then the fallback model.

    Agents must obtain models ONLY from here (CLAUDE.md rule 6). ``cache=True`` opts a call
    into the Redis prompt cache; use it only for prompts without employee-specific data.
    """

    def __init__(
        self,
        *,
        primary_model: str,
        fallback_model: str,
        chat_factory: ChatFactory,
        cache: BaseCache | None = None,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._factory = chat_factory
        self._cache = cache

    @classmethod
    def from_env(
        cls, *, cache: BaseCache | None = None, chat_factory: ChatFactory | None = None
    ) -> ModelRouter:
        factory = chat_factory or _groq_factory(
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        )
        return cls(
            primary_model=os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b"),
            fallback_model=os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"),
            chat_factory=factory,
            cache=cache,
        )

    def _build(self, wrap: Callable[[BaseChatModel], Runnable[Any, Any]], cache: bool) -> Any:
        cache_arg: BaseCache | bool | None = self._cache if cache else False
        primary = wrap(self._factory(self.primary_model, cache_arg))
        fallback = wrap(self._factory(self.fallback_model, cache_arg))
        return primary.with_fallbacks([fallback])

    def plain(self, *, cache: bool = False) -> Any:
        return self._build(lambda m: m, cache)

    def with_tools(self, tools: list[Any], *, cache: bool = False) -> Any:
        return self._build(lambda m: m.bind_tools(tools), cache)

    def structured(self, schema: type[BaseModel], *, cache: bool = False) -> Any:
        """Structured output. Groq's ``gpt-oss`` models sometimes answer a function-calling
        request with a call to a non-existent tool named ``json`` (HTTP 400 ``tool_use_failed``),
        so the default is native JSON-schema output. Override with LLM_STRUCTURED_METHOD
        (``function_calling`` | ``json_schema`` | ``json_mode``).
        """
        method = os.getenv("LLM_STRUCTURED_METHOD", "json_schema")
        return self._build(lambda m: m.with_structured_output(schema, method=method), cache)


# ═════════════════════════ 2. Redis: prompt cache + session store ═════════════════════════
# Cached values may only revive these classes: a tampered Redis entry must not be able to
# instantiate anything else (e.g. a model object with an attacker-controlled base_url).
_CACHE_ALLOWED_OBJECTS = [
    Generation,
    ChatGeneration,
    ChatGenerationChunk,
    AIMessage,
    AIMessageChunk,
]


class RedisPromptCache(BaseCache):
    """LLM response cache in Redis. Async only; every Redis error degrades to a cache miss."""

    def __init__(self, client: Redis, ttl_seconds: int, prefix: str = "llmcache:") -> None:
        self._client = client
        self._ttl = ttl_seconds
        self._prefix = prefix

    def _key(self, prompt: str, llm_string: str) -> str:
        digest = hashlib.sha256(f"{llm_string}\x00{prompt}".encode()).hexdigest()
        return f"{self._prefix}{digest}"

    # The platform is async end to end; sync entry points deliberately bypass the cache.
    def lookup(self, prompt: str, llm_string: str) -> Any:
        return None

    def update(self, prompt: str, llm_string: str, return_val: Any) -> None:
        return None

    def clear(self, **kwargs: Any) -> None:
        return None

    async def alookup(self, prompt: str, llm_string: str) -> Any:
        try:
            raw = await self._client.get(self._key(prompt, llm_string))
            return loads(raw, allowed_objects=_CACHE_ALLOWED_OBJECTS) if raw else None
        except Exception:
            log.warning("cache.lookup_failed", exc_info=True)
            return None

    async def aupdate(self, prompt: str, llm_string: str, return_val: Any) -> None:
        try:
            generations: list[Generation] = list(return_val)
            await self._client.set(self._key(prompt, llm_string), dumps(generations), ex=self._ttl)
        except Exception:
            log.warning("cache.update_failed", exc_info=True)

    async def aclear(self, **kwargs: Any) -> None:
        try:
            async for key in self._client.scan_iter(match=f"{self._prefix}*"):
                await self._client.delete(key)
        except Exception:
            log.warning("cache.clear_failed", exc_info=True)


class SessionStore:
    """Active session status in Redis (``running`` / ``awaiting_approval`` / ``idle``)."""

    def __init__(self, client: Redis | None, ttl_seconds: int) -> None:
        self._client = client
        self._ttl = ttl_seconds

    async def set(self, session_id: str, user_id: str, status: str) -> None:
        if self._client is None:
            return
        value = json.dumps({"user_id": user_id, "status": status, "updated_at": time.time()})
        try:
            await self._client.set(f"session:{session_id}", value, ex=self._ttl)
        except Exception:
            log.warning("session.store_failed", exc_info=True)

    async def get(self, session_id: str) -> dict[str, Any] | None:
        if self._client is None:
            return None
        try:
            raw = await self._client.get(f"session:{session_id}")
            return json.loads(raw) if raw else None
        except Exception:
            log.warning("session.read_failed", exc_info=True)
            return None


@asynccontextmanager
async def open_redis() -> AsyncIterator[Redis | None]:
    """Yield an async Redis client, or None when REDIS_URL is not configured."""
    url = os.getenv("REDIS_URL")
    if not url:
        log.warning("redis.not_configured_cache_and_sessions_disabled")
        yield None
        return
    from redis.asyncio import from_url

    client = from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)
    try:
        try:
            await client.ping()
        except Exception:
            log.warning("redis.unreachable_at_startup_will_degrade", exc_info=True)
        yield client
    finally:
        await client.aclose()


# ═════════════════════════ 3. Supabase checkpointer ═════════════════════════
def _checkpoint_serde() -> Any | None:
    """Encrypted serializer when LANGGRAPH_AES_KEY is set; mandatory in production."""
    if not os.getenv("LANGGRAPH_AES_KEY"):
        if os.getenv("APP_ENV", "development").lower() == "production":
            raise RuntimeError(
                "LANGGRAPH_AES_KEY is required in production (checkpoints hold PII)."
            )
        log.warning("checkpoint.encryption_disabled_development_only")
        return None
    from langgraph.checkpoint.serde.encrypted import EncryptedSerializer

    return EncryptedSerializer.from_pycryptodome_aes()  # reads LANGGRAPH_AES_KEY


@asynccontextmanager
async def open_checkpointer(
    *, allow_memory: bool = False
) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    """Open the Supabase (Postgres) checkpointer and create its tables if needed.

    ``allow_memory=True`` (development only) falls back to an in-memory saver when
    SUPABASE_DB_URL is unset or the database cannot be reached. Production always fails fast.
    """
    url = os.getenv("SUPABASE_DB_URL")
    if not url:
        if allow_memory:
            log.warning("checkpoint.using_in_memory_saver")
            yield MemorySaver()
            return
        raise RuntimeError("SUPABASE_DB_URL is not set; cannot create the Postgres checkpointer.")

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=url,
        max_size=int(os.getenv("CHECKPOINT_POOL_MAX_SIZE", "10")),
        # Required by AsyncPostgresSaver; prepare_threshold=None keeps Supabase's pooler happy.
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
        open=False,
    )
    serde = _checkpoint_serde()
    saver: BaseCheckpointSaver[Any] | None = None
    try:
        await pool.open(wait=True, timeout=float(os.getenv("CHECKPOINT_CONNECT_TIMEOUT", "10")))
        candidate = AsyncPostgresSaver(pool, serde=serde) if serde else AsyncPostgresSaver(pool)
        await candidate.setup()
        saver = candidate
    except Exception as exc:
        await pool.close()
        if not allow_memory:
            raise
        log.warning(
            "checkpoint.database_unreachable_using_in_memory_saver", error=type(exc).__name__
        )
    if saver is None:
        yield MemorySaver()
        return
    try:
        yield saver
    finally:
        await pool.close()


# ═════════════════════════ 4. Nodes ═════════════════════════
async def input_guard_node(state: AgentState) -> dict[str, Any]:
    """Defense in depth: re-screen the (already redacted) query and seed the conversation."""
    text = state.get("redacted_query") or state.get("original_query", "")
    result = await acheck_input(text, state.get("pii_map") or {})
    if not result.allowed:
        return {
            "original_query": "",
            "redacted_query": "",
            "injection_detected": result.injection_detected,
            "guardrail_violations": result.violations,
            "final_answer": result.refusal_message,
            "next_agent": "FINISH",
        }
    return {
        "original_query": "",  # scrub: raw text must not persist in checkpoints
        "redacted_query": result.redacted_text,
        "pii_map": result.pii_map,
        "injection_detected": result.injection_detected,
        "guardrail_violations": result.violations,
        "messages": [HumanMessage(content=result.redacted_text)],
    }


async def screen_retrieval_node(state: AgentState) -> dict[str, Any]:
    """Indirect-injection defense: clean retrieved passages before any later LLM reads them.

    The RAG tool already screens at its boundary; this second layer guarantees that whatever
    reaches the supervisor and the final answer step is clean, whichever agent produced it.
    """
    docs = state.get("retrieved_docs") or []
    result = screen_untrusted_documents(docs)
    if result.docs == docs and not result.violations:
        return {}
    return {
        "retrieved_docs": result.docs,
        "guardrail_violations": [*state.get("guardrail_violations", []), *result.violations],
    }


class TicketDraft(BaseModel):
    """Structured output of the Automation Agent's drafting step."""

    title: str
    description: str
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    category: Literal["network", "hardware", "software", "account_access", "security", "other"] = (
        "other"
    )

    @field_validator("title")
    @classmethod
    def _trim_title(cls, v: str) -> str:
        return v.strip()[:80]


def make_automation_node(router: ModelRouter) -> Callable[..., Any]:
    """Automation Agent: drafts the ticket only. Creation is a separate, gated node.

    (The folder tree has no automation agent file, so this node lives here.)
    """
    chain = AUTOMATION_AGENT_PROMPT | router.structured(TicketDraft)

    async def automation_agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        trace = [*state.get("agent_trace", []), "automation_agent"]
        try:
            draft = await chain.ainvoke({"messages": state.get("messages", [])}, config)
            if isinstance(draft, dict):
                draft = TicketDraft.model_validate(draft)
        except Exception:
            log.exception("automation.draft_failed")
            return {
                "agent_trace": trace,
                "ticket": None,
                "error": "Could not prepare the IT ticket.",
            }

        if draft.title.upper() == "NOT_AN_IT_ISSUE":
            return {"agent_trace": trace, "ticket": None, "handoff_reason": "Not an IT issue."}

        needs_approval = requires_human_approval("create_it_ticket", priority=draft.priority)
        ticket = TicketInfo(
            title=draft.title,
            description=draft.description,
            priority=draft.priority,
            category=draft.category,
            status="draft",
        )
        return {
            "agent_trace": trace,
            "ticket": ticket,
            "hitl_status": "pending" if needs_approval else "not_required",
            "handoff_reason": "Ticket drafted.",
        }

    return automation_agent_node


async def approval_gate_node(state: AgentState) -> dict[str, Any]:
    """Runs AFTER the human decision (the graph pauses before this node).

    Anything other than an explicit approval closes the ticket (fail closed).
    """
    ticket = state.get("ticket")
    if ticket and state.get("hitl_status") != "approved":
        status = "rejected" if state.get("hitl_status") == "rejected" else "not_approved"
        return {"ticket": TicketInfo(**{**ticket, "status": status})}
    return {}


class _RetryableStatus(Exception):
    """Webhook answered 5xx; worth retrying."""


async def _post_ticket_webhook(payload: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
    """Send the signed ticket request to the ticketing system (retries transient failures)."""
    url = os.environ["IT_TICKET_WEBHOOK_URL"]
    secret = os.environ["IT_TICKET_WEBHOOK_SECRET"]
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    headers = {
        "Content-Type": "application/json",
        "X-Signature-SHA256": hmac.new(secret.encode(), body, hashlib.sha256).hexdigest(),
        "Idempotency-Key": idempotency_key,
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=0.5, max=4),
            retry=retry_if_exception_type((httpx.TransportError, _RetryableStatus)),
            reraise=True,
        ):
            with attempt:
                response = await client.post(url, content=body, headers=headers)
                if response.status_code >= 500:
                    raise _RetryableStatus(str(response.status_code))
        response.raise_for_status()
        try:
            data = response.json() if response.content else {}
        except ValueError:
            data = {}
    return {"status_code": response.status_code, "data": data if isinstance(data, dict) else {}}


async def create_ticket_node(state: AgentState) -> dict[str, Any]:
    """Side-effecting step: calls the ticketing webhook. Refuses without required approval."""
    ticket = state.get("ticket")
    if not ticket or ticket.get("status") != "draft":
        return {"error": "There is no ticket draft to create."}

    priority = ticket.get("priority", "medium")
    if requires_human_approval("create_it_ticket", priority=priority) and (
        state.get("hitl_status") != "approved"
    ):
        log.error("ticket.blocked_missing_approval", priority=priority)
        return {
            "ticket": TicketInfo(**{**ticket, "status": "not_approved"}),
            "error": "Ticket creation requires approval.",
        }

    pii_map = state.get("pii_map") or {}
    title = rehydrate(ticket.get("title", ""), pii_map)
    # The employee's own words go to the internal IT desk, never to an LLM.
    description = rehydrate(ticket.get("description", ""), pii_map)
    payload = {
        "requester_id": state.get("user_id", ""),
        "title": title,
        "description": description,
        "priority": priority,
        "category": ticket.get("category", "other"),
        "approved_by": state.get("hitl_reviewer"),
    }
    idem = hashlib.sha256(
        f"{state.get('session_id', '')}\x00{title}\x00{description}".encode()
    ).hexdigest()[:32]
    try:
        result = await _post_ticket_webhook(payload, idempotency_key=idem)
    except (httpx.HTTPError, _RetryableStatus, KeyError):
        log.exception("ticket.webhook_failed")
        return {
            "ticket": TicketInfo(**{**ticket, "status": "failed"}),
            "error": "The ticketing system is unavailable; the ticket was not created.",
        }

    data = result["data"]
    created = TicketInfo(
        **{**ticket, "status": "created", "webhook_status_code": result["status_code"]}
    )
    ticket_id = data.get("ticket_id") or data.get("id")
    if ticket_id:
        created["ticket_id"] = str(ticket_id)
    return {"ticket": created, "agent_trace": [*state.get("agent_trace", []), "create_ticket"]}


def _format_policy_context(docs: list[dict[str, Any]] | None) -> str:
    if not docs:
        return "none"
    return "\n\n".join(f"[{d.get('source', 'unknown')}] {d.get('snippet', '')}" for d in docs[:6])


def _format_employee_data(rows: list[dict[str, Any]] | None) -> str:
    return json.dumps(rows, default=str)[:4000] if rows else "none"


def _format_ticket(ticket: TicketInfo | None) -> str:
    return json.dumps(dict(ticket), default=str) if ticket else "none"


def make_finalize_node(router: ModelRouter) -> Callable[..., Any]:
    """Compose the final answer, then run the output guardrails.

    The stored answer keeps placeholders; ``GraphRuntime`` restores the employee's own
    values on the way out. Not cached: the prompt contains employee-specific data.
    """
    chain = FINAL_ANSWER_PROMPT | router.plain() | StrOutputParser()

    async def finalize_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        error = state.get("error")
        text = state.get("final_answer")  # already set when the input guard refused
        if not text:
            try:
                text = await chain.ainvoke(
                    {
                        "redacted_query": state.get("redacted_query", ""),
                        "policy_context": _format_policy_context(state.get("retrieved_docs")),
                        "employee_data": _format_employee_data(state.get("sql_result")),
                        "ticket": _format_ticket(state.get("ticket")),
                        "approval_status": state.get("hitl_status", "not_required"),
                        "errors": error or "none",
                    },
                    config,
                )
            except Exception:
                log.exception("finalize.llm_failed")
                text, error = LLM_UNAVAILABLE_MESSAGE, "Both language models failed."

        guarded = check_output(
            tidy_answer(text, state.get("pii_map")), {}
        )  # screens + masks; placeholders stay intact
        return {
            "final_answer": guarded.text,
            "messages": [AIMessage(content=guarded.text)],
            "guardrail_violations": [*state.get("guardrail_violations", []), *guarded.violations],
            "llm_fallback_used": _fallback_triggered(config),
            "error": error,
        }

    return finalize_node


# ═════════════════════════ 5. Graph assembly ═════════════════════════
def build_graph(router: ModelRouter, checkpointer: BaseCheckpointSaver[Any]) -> CompiledStateGraph:
    """Wire the supervisor graph.

    input_guard -> supervisor -> {retrieval_agent | code_agent | automation_agent} -> supervisor
    (retrieval_agent -> screen_retrieval -> supervisor: untrusted passages are screened)
    automation_agent -> [approval_gate (HITL pause)] -> create_ticket -> supervisor
    supervisor -> finalize -> END
    """
    from agents.orchestrator.agent import make_supervisor_node
    from agents.specialists.code_agent.agent import make_code_node
    from agents.specialists.retrieval_agent.agent import make_retrieval_node
    from orchestration.router import (
        route_after_approval,
        route_after_automation,
        route_after_input_guard,
        route_from_supervisor,
    )

    builder = StateGraph(AgentState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node("supervisor", make_supervisor_node(router))
    builder.add_node("retrieval_agent", make_retrieval_node(router))
    builder.add_node("screen_retrieval", screen_retrieval_node)
    builder.add_node("code_agent", make_code_node(router))
    builder.add_node("automation_agent", make_automation_node(router))
    builder.add_node(HITL_NODE, approval_gate_node)
    builder.add_node("create_ticket", create_ticket_node)
    builder.add_node("finalize", make_finalize_node(router))

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard", route_after_input_guard, {"supervisor": "supervisor", "finalize": "finalize"}
    )
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "retrieval_agent": "retrieval_agent",
            "code_agent": "code_agent",
            "automation_agent": "automation_agent",
            "finalize": "finalize",
        },
    )
    builder.add_edge("retrieval_agent", "screen_retrieval")
    builder.add_edge("screen_retrieval", "supervisor")
    builder.add_edge("code_agent", "supervisor")
    builder.add_conditional_edges(
        "automation_agent",
        route_after_automation,
        {HITL_NODE: HITL_NODE, "create_ticket": "create_ticket", "supervisor": "supervisor"},
    )
    builder.add_conditional_edges(
        HITL_NODE, route_after_approval, {"create_ticket": "create_ticket", "finalize": "finalize"}
    )
    builder.add_edge("create_ticket", "supervisor")
    builder.add_edge("finalize", END)

    # Static HITL: the run pauses BEFORE the gate whenever a ticket needs human approval.
    return builder.compile(checkpointer=checkpointer, interrupt_before=[HITL_NODE])


# ═════════════════════════ 6. Runtime (the API-facing facade) ═════════════════════════
class SessionOwnershipError(PermissionError):
    """The session belongs to a different employee."""


class PendingApprovalError(RuntimeError):
    """The session is waiting for a human decision and cannot take a new message."""


class NoPendingApprovalError(RuntimeError):
    """There is nothing to approve for this session."""


@dataclass(frozen=True)
class TurnResult:
    """What the API layer returns to the employee (PII already restored)."""

    session_id: str
    answer: str
    agent_trace: list[str] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    ticket: dict[str, Any] | None = None
    requires_approval: bool = False
    llm_fallback_used: bool = False
    blocked: bool = False
    violations: list[str] = field(default_factory=list)
    error: str | None = None  # internal failure note (tool/model outage); not shown to the API


@dataclass
class _Prepared:
    config: RunnableConfig
    probe: FallbackProbe
    graph_input: AgentState


_WORD_RE = re.compile(r"\S+\s*")


def _chunk_text(text: str) -> list[str]:
    """Split an answer into word-sized chunks for streaming (after guardrails, never before)."""
    return _WORD_RE.findall(text) or [text]


class GraphRuntime:
    """Run, stream and resume conversation turns. API code must go through this class."""

    def __init__(
        self,
        *,
        graph: CompiledStateGraph,
        router: ModelRouter,
        sessions: SessionStore,
        redis: Redis | None = None,
    ) -> None:
        self.graph = graph
        self.router = router
        self.sessions = sessions
        self.redis = redis  # shared with the API layer (rate limits, webhook status, cron locks)

    # ── helpers ──
    def _config(
        self, session_id: str, user_id: str | None = None
    ) -> tuple[RunnableConfig, FallbackProbe]:
        probe = FallbackProbe()
        user_hash = hashlib.sha256((user_id or "").encode()).hexdigest()[:12]
        config: RunnableConfig = {
            "configurable": {"thread_id": session_id},
            "callbacks": [probe],
            "recursion_limit": RECURSION_LIMIT,
            "tags": ["hr-it-copilot"],
            "metadata": {"session_id": session_id, "user_hash": user_hash},
        }
        return config, probe

    async def _prepare(self, session_id: str, user_id: str, message: str) -> _Prepared | TurnResult:
        config, probe = self._config(session_id, user_id)
        snapshot = await self.graph.aget_state(config)
        values = snapshot.values or {}

        owner = values.get("user_id")
        if owner and owner != user_id:
            raise SessionOwnershipError("This session belongs to another employee.")
        if snapshot.next:
            raise PendingApprovalError("This session is waiting for a reviewer's decision.")

        guard = await acheck_input(message, values.get("pii_map") or {})
        if not guard.allowed:
            return TurnResult(
                session_id=session_id,
                answer=guard.refusal_message or "",
                blocked=True,
                violations=guard.violations,
            )

        graph_input = initial_state(session_id=session_id, user_id=user_id, original_query="")
        graph_input["redacted_query"] = guard.redacted_text
        graph_input["pii_map"] = guard.pii_map
        graph_input["injection_detected"] = guard.injection_detected
        graph_input["guardrail_violations"] = guard.violations
        return _Prepared(config=config, probe=probe, graph_input=graph_input)

    async def _finish(
        self, session_id: str, config: RunnableConfig, probe: FallbackProbe
    ) -> TurnResult:
        snapshot = await self.graph.aget_state(config)
        values: dict[str, Any] = dict(snapshot.values or {})
        user_id = str(values.get("user_id", ""))
        pii_map: dict[str, str] = values.get("pii_map") or {}

        ticket = values.get("ticket")
        caller_ticket = (
            {
                **ticket,
                "title": rehydrate(ticket.get("title", ""), pii_map),
                "description": rehydrate(ticket.get("description", ""), pii_map),
            }
            if ticket
            else None
        )
        fallback_used = bool(values.get("llm_fallback_used")) or probe.fallback_triggered
        base: dict[str, Any] = {
            "session_id": session_id,
            "agent_trace": list(values.get("agent_trace", [])),
            "sources": list(values.get("retrieved_docs") or []),
            "ticket": caller_ticket,
            "llm_fallback_used": fallback_used,
            "violations": list(values.get("guardrail_violations", [])),
            "error": values.get("error"),
        }

        if snapshot.next:  # paused at the HITL gate
            await self.sessions.set(session_id, user_id, "awaiting_approval")
            title = caller_ticket["title"] if caller_ticket else "your request"
            priority = caller_ticket.get("priority", "medium") if caller_ticket else "medium"
            answer = (
                f"I've prepared an IT ticket ('{title}', {priority} priority). A reviewer must "
                "approve it before it is submitted."
            )
            return TurnResult(answer=answer, requires_approval=True, **base)

        await self.sessions.set(session_id, user_id, "idle")
        answer = rehydrate(str(values.get("final_answer") or ""), pii_map)
        return TurnResult(answer=answer, **base)

    # ── public API ──
    async def run_turn(self, *, session_id: str, user_id: str, message: str) -> TurnResult:
        prepared = await self._prepare(session_id, user_id, message)
        if isinstance(prepared, TurnResult):
            return prepared
        await self.sessions.set(session_id, user_id, "running")
        try:
            await self.graph.ainvoke(prepared.graph_input, prepared.config)
        except Exception:
            await self.sessions.set(session_id, user_id, "error")
            raise
        return await self._finish(session_id, prepared.config, prepared.probe)

    async def stream_turn(
        self, *, session_id: str, user_id: str, message: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE-style events: agent, token, sources, approval_required, done.

        Tokens are streamed from the guarded final answer, never from raw model output.
        """
        prepared = await self._prepare(session_id, user_id, message)
        if isinstance(prepared, TurnResult):
            yield {"event": "token", "data": prepared.answer}
            yield {"event": "done", "data": {"blocked": True, "violations": prepared.violations}}
            return

        await self.sessions.set(session_id, user_id, "running")
        try:
            async for update in self.graph.astream(
                prepared.graph_input, prepared.config, stream_mode="updates"
            ):
                for node in update:
                    if not node.startswith("__"):
                        yield {"event": "agent", "data": node}
        except Exception:
            await self.sessions.set(session_id, user_id, "error")
            raise

        result = await self._finish(session_id, prepared.config, prepared.probe)
        for event in self._result_events(result):
            yield event

    @staticmethod
    def _result_events(result: TurnResult) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if result.requires_approval:
            events.append({"event": "approval_required", "data": result.ticket})
            events.append({"event": "token", "data": result.answer})
        else:
            if result.sources:
                events.append({"event": "sources", "data": result.sources})
            events += [{"event": "token", "data": chunk} for chunk in _chunk_text(result.answer)]
        events.append(
            {
                "event": "done",
                "data": {
                    "agent_trace": result.agent_trace,
                    "llm_fallback_used": result.llm_fallback_used,
                    "requires_approval": result.requires_approval,
                },
            }
        )
        return events

    async def pending_ticket(self, session_id: str) -> dict[str, Any] | None:
        """The ticket draft awaiting approval for a session, if any (for reviewer UIs)."""
        config, _ = self._config(session_id)
        snapshot = await self.graph.aget_state(config)
        if HITL_NODE not in snapshot.next:
            return None
        pii_map = (snapshot.values or {}).get("pii_map") or {}
        ticket = (snapshot.values or {}).get("ticket") or {}
        return {
            **ticket,
            "title": rehydrate(ticket.get("title", ""), pii_map),
            "description": rehydrate(ticket.get("description", ""), pii_map),
        }

    async def resume_after_review(
        self, session_id: str, *, approved: bool, reviewer: str, comment: str | None = None
    ) -> TurnResult:
        """Record the reviewer's decision and resume the paused graph.

        Authorizing the reviewer is the API layer's job.
        """
        config, probe = self._config(session_id)
        snapshot = await self.graph.aget_state(config)
        if HITL_NODE not in snapshot.next:
            raise NoPendingApprovalError("No approval is pending for this session.")

        await self.graph.aupdate_state(
            config,
            {
                "hitl_status": "approved" if approved else "rejected",
                "hitl_reviewer": reviewer,
                "hitl_comment": comment,
            },
            as_node="automation_agent",
        )
        user_id = str((snapshot.values or {}).get("user_id", ""))
        await self.sessions.set(session_id, user_id, "running")
        await self.graph.ainvoke(None, config)
        return await self._finish(session_id, config, probe)


@asynccontextmanager
async def open_runtime(
    *,
    allow_memory_checkpointer: bool = False,
    chat_factory: ChatFactory | None = None,
) -> AsyncIterator[GraphRuntime]:
    """Open Redis + the Supabase checkpointer and build the graph (use in FastAPI lifespan)."""
    async with (
        open_redis() as redis_client,
        open_checkpointer(allow_memory=allow_memory_checkpointer) as checkpointer,
    ):
        cache = (
            RedisPromptCache(redis_client, int(os.getenv("PROMPT_CACHE_TTL_SECONDS", "3600")))
            if redis_client is not None
            else None
        )
        router = ModelRouter.from_env(cache=cache, chat_factory=chat_factory)
        graph = build_graph(router, checkpointer)
        sessions = SessionStore(redis_client, int(os.getenv("SESSION_TTL_SECONDS", "1800")))
        yield GraphRuntime(graph=graph, router=router, sessions=sessions, redis=redis_client)