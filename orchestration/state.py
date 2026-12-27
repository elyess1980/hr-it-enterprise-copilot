"""Shared state for the LangGraph supervisor graph.

Every agent reads from and writes to this TypedDict. It is the single channel
for agent-to-agent messaging; agents never call each other directly.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# Names of the nodes the supervisor can hand off to.
AgentName = Literal["retrieval_agent", "code_agent", "automation_agent"]
# Where the supervisor can route next (a specialist, or finish).
Route = AgentName | Literal["FINISH"]

HitlStatus = Literal["not_required", "pending", "approved", "rejected"]
Intent = Literal["hr_policy", "employee_data", "it_issue", "unknown"]


class TicketInfo(TypedDict, total=False):
    """IT ticket produced by the Automation Agent."""

    ticket_id: str
    title: str
    description: str
    priority: Literal["low", "medium", "high", "critical"]
    category: str
    status: str  # draft | created | failed | rejected | not_approved
    webhook_status_code: int


class AgentState(TypedDict, total=False):
    """Shared graph state (Supervisor pattern).

    `total=False` lets nodes return partial updates. `messages` uses the
    `add_messages` reducer so updates append instead of overwrite.
    """

    # ── Conversation ──────────────────────────────────────────────
    messages: Annotated[list[AnyMessage], add_messages]

    # ── Identity & session ────────────────────────────────────────
    session_id: str
    user_id: str  # authenticated employee id (scopes SQL queries)

    # ── Security: input handling ──────────────────────────────────
    original_query: str  # raw input; NEVER sent to the LLM or logged
    redacted_query: str  # PII-free text; the only version the LLM sees
    pii_map: dict[str, str]  # placeholder -> original value, for re-hydration
    injection_detected: bool
    guardrail_violations: list[str]

    # ── Supervisor routing & handoffs ─────────────────────────────
    intent: Intent
    next_agent: Route
    handoff_reason: str
    agent_trace: list[str]  # ordered list of agents that have run
    iteration_count: int  # loop guard for the supervisor

    # ── Specialist outputs ────────────────────────────────────────
    retrieved_docs: list[dict[str, Any]]  # RAG chunks with source + score
    sql_query: str | None
    sql_result: list[dict[str, Any]] | None
    ticket: TicketInfo | None

    # ── Human-in-the-loop (interrupt_before) ──────────────────────
    hitl_status: HitlStatus
    hitl_reviewer: str | None
    hitl_comment: str | None

    # ── Final answer ──────────────────────────────────────────────
    final_answer: str | None

    # ── Reliability ───────────────────────────────────────────────
    llm_fallback_used: bool
    error: str | None


MAX_SUPERVISOR_ITERATIONS = 5


def initial_state(
    *,
    session_id: str,
    user_id: str,
    original_query: str,
) -> AgentState:
    """Build a clean starting state for a new conversation turn."""
    return AgentState(
        session_id=session_id,
        user_id=user_id,
        original_query=original_query,
        redacted_query="",
        pii_map={},
        injection_detected=False,
        guardrail_violations=[],
        intent="unknown",
        next_agent="FINISH",
        handoff_reason="",
        agent_trace=[],
        iteration_count=0,
        retrieved_docs=[],
        sql_query=None,
        sql_result=None,
        ticket=None,
        hitl_status="not_required",
        hitl_reviewer=None,
        hitl_comment=None,
        final_answer=None,
        llm_fallback_used=False,
        error=None,
    )
