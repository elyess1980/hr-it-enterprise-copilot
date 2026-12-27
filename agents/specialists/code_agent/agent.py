"""Code Agent: employee data via the read-only SQL tool, plus sandboxed calculations.

Owns ``query_employee_data`` and ``run_python_sandbox``. The employee id is injected from the
graph state by the tool loop, so the model can neither see nor change whose data is read.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import structlog
from langchain_core.runnables import RunnableConfig

from agents.tool_loop import ToolOutput, run_tool_loop
from orchestration.graph import ModelRouter
from orchestration.state import AgentState
from prompts.library.specialists_prompts import CODE_AGENT_PROMPT
from tools.registry import ToolRegistry

log = structlog.get_logger(__name__)

AGENT_NAME = "code_agent"
MAX_ROUNDS = 3
MAX_ROWS = 50
MAX_CALC_OUTPUT_CHARS = 500


def _rows_and_query(
    outputs: list[ToolOutput],
) -> tuple[list[dict[str, Any]], str | None, list[str]]:
    """Turn tool outputs into state rows, a content-free query summary, and tool errors."""
    rows: list[dict[str, Any]] = []
    queries: list[str] = []
    errors: list[str] = []
    for output in outputs:
        result = output.result
        if "error" in result:
            errors.append(str(result["error"]))
            continue
        if output.name == "query_employee_data":
            dataset = str(result.get("dataset", ""))
            queries.append(f"{dataset}({', '.join(result.get('columns', []))})")
            rows += [{"dataset": dataset, **row} for row in result.get("rows", [])]
        elif output.name == "run_python_sandbox":
            if result.get("exit_code") == 0 and not result.get("timed_out"):
                text = str(result.get("stdout", "")).strip()[:MAX_CALC_OUTPUT_CHARS]
                if text:
                    rows.append({"dataset": "calculation", "output": text})
            else:
                errors.append("The calculation could not be completed.")
    return rows[:MAX_ROWS], "; ".join(queries) or None, errors


def make_code_node(router: ModelRouter, registry: ToolRegistry | None = None) -> Callable[..., Any]:
    from tools.registry import get_registry

    tools = (registry or get_registry()).tools_for(AGENT_NAME)
    llm = router.with_tools(tools)

    async def code_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        trace = [*state.get("agent_trace", []), AGENT_NAME]
        try:
            loop = await run_tool_loop(
                prompt=CODE_AGENT_PROMPT,
                llm_with_tools=llm,
                tools=tools,
                state=state,
                config=config,
                max_rounds=MAX_ROUNDS,
            )
        except Exception:
            log.exception("code_agent.failed")
            return {
                "agent_trace": trace,
                "sql_result": [],
                "sql_query": None,
                "error": "The employee data service is temporarily unavailable.",
            }

        rows, query, errors = _rows_and_query(loop.outputs)
        update: dict[str, Any] = {"agent_trace": trace, "sql_result": rows, "sql_query": query}
        if not rows and errors:
            update["error"] = errors[0]
        return update

    return code_node
