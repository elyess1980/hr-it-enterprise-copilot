"""Supervisor: decides which specialist acts next, or that the work is finished.

The LLM only *proposes* a route (structured output). This node then validates it, and
``orchestration/router.py`` enforces it again at the edge. The supervisor never sees employee
data: its prompt contains the redacted query, recent redacted history, and a findings summary
made of counts only (no values), which also makes its calls safe for the Redis prompt cache.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import structlog
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from orchestration.graph import ModelRouter
from orchestration.router import SPECIALISTS
from orchestration.state import MAX_SUPERVISOR_ITERATIONS, AgentState, Intent, Route
from prompts.library.supervisor_prompt import SUPERVISOR_ROUTING_PROMPT

log = structlog.get_logger(__name__)

HISTORY_MESSAGES = 6


class RouteDecision(BaseModel):
    """Structured output of the supervisor LLM."""

    intent: Literal["hr_policy", "employee_data", "it_issue", "unknown"] = "unknown"
    next_agent: Literal["retrieval_agent", "code_agent", "automation_agent", "FINISH"]
    reason: str = Field(default="", max_length=300)


def summarize_findings(state: AgentState) -> str:
    """What has been done so far, as counts and statuses only (never values)."""
    lines: list[str] = []
    trace = state.get("agent_trace", [])
    if "retrieval_agent" in trace:
        lines.append(
            f"retrieval_agent: {len(state.get('retrieved_docs') or [])} policy passages found"
        )
    if "code_agent" in trace:
        lines.append(f"code_agent: {len(state.get('sql_result') or [])} data rows returned")
    if "automation_agent" in trace:
        ticket = state.get("ticket")
        lines.append(
            f"automation_agent: ticket {ticket.get('status') if ticket else 'not drafted'}"
        )
    if state.get("error"):
        lines.append("an error occurred in a previous step")
    return "\n".join(lines) or "nothing yet"


def make_supervisor_node(router: ModelRouter) -> Callable[..., Any]:
    chain = SUPERVISOR_ROUTING_PROMPT | router.structured(RouteDecision, cache=True)

    async def supervisor_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        iteration = state.get("iteration_count", 0) + 1
        trace = list(state.get("agent_trace", []))

        if iteration > MAX_SUPERVISOR_ITERATIONS:
            log.warning("supervisor.iteration_limit", iterations=iteration)
            return {
                "next_agent": "FINISH",
                "iteration_count": iteration,
                "handoff_reason": "Iteration limit reached.",
            }

        history = list(state.get("messages", []))[:-1][-HISTORY_MESSAGES:]
        try:
            decision = await chain.ainvoke(
                {
                    "history": history,
                    "redacted_query": state.get("redacted_query", ""),
                    "agent_trace": trace,
                    "iteration_count": iteration,
                    "max_iterations": MAX_SUPERVISOR_ITERATIONS,
                    "findings": summarize_findings(state),
                },
                config,
            )
            if isinstance(decision, dict):
                decision = RouteDecision.model_validate(decision)
        except Exception:
            log.exception("supervisor.routing_failed")
            return {
                "next_agent": "FINISH",
                "iteration_count": iteration,
                "handoff_reason": "Routing failed.",
                "error": "I could not work out how to handle this request.",
            }

        next_agent: Route = decision.next_agent
        reason = decision.reason
        if next_agent in SPECIALISTS and next_agent in trace:
            next_agent, reason = "FINISH", "Agent already handled its part."
        intent: Intent = decision.intent
        log.info("supervisor.decision", intent=intent, next_agent=next_agent, iteration=iteration)
        return {
            "intent": intent,
            "next_agent": next_agent,
            "handoff_reason": reason,
            "iteration_count": iteration,
        }

    return supervisor_node
