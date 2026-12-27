"""Retrieval Agent: HR policy questions via RAG (owns ``search_hr_policies`` only)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import structlog
from langchain_core.runnables import RunnableConfig

from agents.tool_loop import run_tool_loop
from orchestration.graph import ModelRouter
from orchestration.state import AgentState
from prompts.library.specialists_prompts import RETRIEVAL_AGENT_PROMPT
from tools.registry import ToolRegistry

log = structlog.get_logger(__name__)

AGENT_NAME = "retrieval_agent"
MAX_ROUNDS = 2  # a first search, plus at most one reformulated search
MAX_DOCS = 8


def make_retrieval_node(
    router: ModelRouter, registry: ToolRegistry | None = None
) -> Callable[..., Any]:
    from tools.registry import get_registry

    tools = (registry or get_registry()).tools_for(AGENT_NAME)
    llm = router.with_tools(tools)

    async def retrieval_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        trace = [*state.get("agent_trace", []), AGENT_NAME]
        try:
            loop = await run_tool_loop(
                prompt=RETRIEVAL_AGENT_PROMPT,
                llm_with_tools=llm,
                tools=tools,
                state=state,
                config=config,
                max_rounds=MAX_ROUNDS,
            )
        except Exception:
            log.exception("retrieval_agent.failed")
            return {
                "agent_trace": trace,
                "retrieved_docs": [],
                "error": "The HR policy search is temporarily unavailable.",
            }

        docs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        errors: list[str] = []
        for output in loop.outputs:
            if output.name != "search_hr_policies":
                continue
            if "error" in output.result:
                errors.append(str(output.result["error"]))
            for doc in output.result.get("documents", []):
                key = (str(doc.get("source", "")), str(doc.get("snippet", ""))[:120])
                if key not in seen:
                    seen.add(key)
                    docs.append(doc)
        docs.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)

        update: dict[str, Any] = {"agent_trace": trace, "retrieved_docs": docs[:MAX_DOCS]}
        if not docs and errors:
            update["error"] = errors[0]
        return update

    return retrieval_node
