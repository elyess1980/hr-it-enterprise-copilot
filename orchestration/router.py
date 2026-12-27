"""Routing decisions for the supervisor graph (explicit handoffs, CLAUDE.md rule 3).

Pure functions of ``AgentState``: no I/O, no LLM calls, so every handoff is deterministic and
unit-testable. The supervisor *proposes* ``next_agent``; these functions *enforce* it:

- only known specialists can be entered,
- an agent that already ran this turn is never re-entered (loop guard),
- the iteration cap always ends the run,
- anything that needs human approval goes through the approval gate, and the gate only lets
  an explicit ``approved`` decision reach ticket creation (fail closed).

The returned names are the keys of the ``path_map`` in ``orchestration/graph.py::build_graph``.
"""

from __future__ import annotations

from typing import Final

from governance.guardrails.safety import requires_human_approval
from orchestration.state import MAX_SUPERVISOR_ITERATIONS, AgentState

# Must equal ``HITL_NODE`` in graph.py (asserted by the test-suite).
APPROVAL_NODE: Final = "approval_gate"
SPECIALISTS: Final[tuple[str, ...]] = ("retrieval_agent", "code_agent", "automation_agent")


def route_after_input_guard(state: AgentState) -> str:
    """A refusal from the input guard already carries the final answer: skip the agents."""
    return "finalize" if state.get("final_answer") else "supervisor"


def route_from_supervisor(state: AgentState) -> str:
    """Enforce the supervisor's proposal: a specialist node name, or ``finalize``."""
    target = state.get("next_agent", "FINISH")
    if target not in SPECIALISTS:
        return "finalize"
    if state.get("iteration_count", 0) > MAX_SUPERVISOR_ITERATIONS:
        return "finalize"
    if target in state.get("agent_trace", []):
        return "finalize"  # each specialist runs at most once per turn
    return target


def route_after_automation(state: AgentState) -> str:
    """After the ticket draft: pause for approval, create directly, or go back to the supervisor."""
    ticket = state.get("ticket")
    if not ticket or ticket.get("status") != "draft":
        return "supervisor"
    needs_approval = state.get("hitl_status") == "pending" or requires_human_approval(
        "create_it_ticket", priority=ticket.get("priority")
    )
    return APPROVAL_NODE if needs_approval else "create_ticket"


def route_after_approval(state: AgentState) -> str:
    """Only an explicit approval creates the ticket; every other state ends the run."""
    return "create_ticket" if state.get("hitl_status") == "approved" else "finalize"
