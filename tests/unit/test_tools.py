"""Tools: SQL query builder, sandbox, rank fusion, registry ownership."""

from __future__ import annotations

import sys

import pytest
from langchain_core.documents import Document

from tools.definitions import sandbox_tool as sb
from tools.definitions import sql_tool as sq
from tools.definitions.rag_tool import reciprocal_rank_fusion
from tools.registry import ToolRegistry, build_default_registry


# ───────────── registry ─────────────
def test_registry_assigns_each_tool_to_one_agent() -> None:
    registry = build_default_registry()
    assert registry.describe() == {
        "retrieval_agent": ["search_hr_policies"],
        "code_agent": ["query_employee_data", "run_python_sandbox"],
        "automation_agent": [],
    }


requires_posix = pytest.mark.skipif(sys.platform == "win32", reason="sandbox needs POSIX")


def test_registry_refuses_cross_agent_access() -> None:
    registry = build_default_registry()
    with pytest.raises(PermissionError):
        registry.get("query_employee_data", agent="retrieval_agent")


def test_registry_rejects_duplicates_and_unknown_agents() -> None:
    registry = build_default_registry()
    tool = registry.get("search_hr_policies")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool, owner="retrieval_agent")
    with pytest.raises(ValueError, match="Unknown agent"):
        ToolRegistry().register(tool, owner="root")


# ───────────── SQL builder ─────────────
def test_sql_is_parameterized_and_allow_listed() -> None:
    query, fetch_limit, columns = sq.build_query("leave_balance", ["remaining_days"], 5)
    text = query.as_string(None)
    assert text == (
        'SELECT "remaining_days" FROM "hr"."leave_balances" '
        'WHERE "employee_id" = %s ORDER BY "leave_type" ASC LIMIT %s'
    )
    assert fetch_limit == 6 and columns == ("remaining_days",)


@pytest.mark.parametrize(
    "args",
    [
        ("leave_balance", ["salary"], 5),
        ("leave_balance", ["remaining_days; DROP TABLE x"], 5),
        ("payroll", None, 5),
        ("leave_balance", None, 0),
        ("leave_balance", None, 999),
    ],
)
def test_sql_rejects_anything_outside_the_allow_list(args: tuple) -> None:
    with pytest.raises(sq.SQLToolError):
        sq.build_query(*args)


async def test_sql_requires_an_authenticated_employee() -> None:
    with pytest.raises(sq.SQLToolError):
        await sq.fetch_employee_data("", "leave_balance")


# ───────────── sandbox ─────────────
@requires_posix
async def test_sandbox_runs_allowed_code() -> None:
    result = await sb.execute_python("import math\nprint(round(math.sqrt(144) + 3.5, 2))")
    assert result.exit_code == 0 and result.stdout.strip() == "15.5"


@pytest.mark.parametrize(
    "code",
    [
        "import os\nprint(os.listdir('.'))",
        "import subprocess",
        "print(().__class__.__bases__)",
        "open('x', 'w')",
        "eval('1+1')",
        "from socket import socket",
        "",
        "x = (",
    ],
)
async def test_sandbox_blocks_dangerous_code_statically(code: str) -> None:
    with pytest.raises(sb.SandboxViolation):
        await sb.execute_python(code)


@requires_posix
async def test_sandbox_enforces_time_memory_and_output_limits() -> None:
    loop = await sb.execute_python("while True:\n    pass")
    assert loop.timed_out
    memory = await sb.execute_python("x = 'a' * (10**9)\nprint(len(x))")
    assert memory.exit_code != 0 and "MemoryError" in memory.stderr
    big = await sb.execute_python("print('x' * 100000)")
    assert big.output_truncated and len(big.stdout) <= sb.MAX_OUTPUT_BYTES


@requires_posix
async def test_sandbox_runtime_layer_blocks_sockets_even_without_static_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sb, "validate_code", lambda code: None)  # simulate a static-check bypass
    result = await sb.execute_python("import socket\nsocket.socket()")
    assert result.exit_code != 0 and "blocked operation" in result.stderr


async def test_sandbox_tool_returns_errors_instead_of_raising() -> None:
    out = await sb.run_python_sandbox.ainvoke({"code": "import os"})
    assert "error" in out and "not allowed" in out["error"]


# ───────────── rank fusion ─────────────
def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    dense = [Document(page_content="x"), Document(page_content="y")]
    sparse = [Document(page_content="y"), Document(page_content="z")]
    fused = reciprocal_rank_fusion([dense, sparse], limit=3)
    assert [d.page_content for d, _ in fused] == ["y", "x", "z"]
    assert fused[0][1] > fused[1][1]


def test_reciprocal_rank_fusion_respects_limit_and_empty_input() -> None:
    docs = [Document(page_content=str(i)) for i in range(10)]
    assert len(reciprocal_rank_fusion([docs], limit=4)) == 4
    assert reciprocal_rank_fusion([], limit=4) == []