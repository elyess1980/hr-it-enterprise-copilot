"""Routing decisions are pure functions of state: test them exhaustively."""

from __future__ import annotations

import pytest

from orchestration import graph as graph_module
from orchestration import router as r
from orchestration.state import MAX_SUPERVISOR_ITERATIONS, initial_state


def test_approval_node_name_matches_graph() -> None:
    assert r.APPROVAL_NODE == graph_module.HITL_NODE


def test_input_guard_routing() -> None:
    assert r.route_after_input_guard({"final_answer": "refused"}) == "finalize"
    assert r.route_after_input_guard({}) == "supervisor"


@pytest.mark.parametrize("agent", list(r.SPECIALISTS))
def test_specialists_are_routed(agent: str) -> None:
    assert r.route_from_supervisor({"next_agent": agent, "agent_trace": []}) == agent


@pytest.mark.parametrize("target", ["FINISH", "root_shell", "", None])
def test_anything_else_finishes(target: str | None) -> None:
    assert r.route_from_supervisor({"next_agent": target}) == "finalize"


def test_agent_never_runs_twice() -> None:
    assert (
        r.route_from_supervisor({"next_agent": "code_agent", "agent_trace": ["code_agent"]})
        == "finalize"
    )


def test_iteration_cap_always_ends_the_run() -> None:
    state = {"next_agent": "code_agent", "iteration_count": MAX_SUPERVISOR_ITERATIONS + 1}
    assert r.route_from_supervisor(state) == "finalize"  # type: ignore[arg-type]


def ticket_state(priority: str, status: str = "draft", **extra: object) -> dict:
    return {"ticket": {"priority": priority, "status": status}, **extra}


@pytest.mark.parametrize(
    ("priority", "target"),
    [
        ("high", "approval_gate"),
        ("critical", "approval_gate"),
        ("low", "create_ticket"),
        ("medium", "create_ticket"),
    ],
)
def test_ticket_routing_by_priority(priority: str, target: str) -> None:
    assert r.route_after_automation(ticket_state(priority)) == target  # type: ignore[arg-type]


def test_pending_flag_forces_the_gate_even_for_low_priority() -> None:
    assert r.route_after_automation(ticket_state("low", hitl_status="pending")) == "approval_gate"  # type: ignore[arg-type]


def test_no_draft_goes_back_to_supervisor() -> None:
    assert r.route_after_automation({"ticket": None}) == "supervisor"
    assert r.route_after_automation(ticket_state("high", "created")) == "supervisor"  # type: ignore[arg-type]


def test_only_explicit_approval_creates_a_ticket() -> None:
    assert r.route_after_approval({"hitl_status": "approved"}) == "create_ticket"
    for status in ("rejected", "pending", "not_required", None):
        assert r.route_after_approval({"hitl_status": status}) == "finalize"  # type: ignore[arg-type]


def test_initial_state_is_clean() -> None:
    state = initial_state(session_id="s", user_id="u", original_query="q")
    assert state["agent_trace"] == [] and state["hitl_status"] == "not_required"
    assert state["ticket"] is None and state["final_answer"] is None
