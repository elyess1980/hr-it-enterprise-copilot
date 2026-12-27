"""Bounded tool-calling loop shared by the specialist agents.

(Not in the original folder tree: it keeps the two specialists free of duplicated loop code.)

Properties:
- At most ``max_rounds`` rounds of tool calls and ``max_calls_per_round`` calls per round.
- Tools come only from the agent's own list (Single Responsibility). A call to any other
  tool name is answered with an error and never executed.
- Tools that read graph state (``InjectedState``) receive ONLY ``user_id``, injected by
  ``ToolNode``. The model cannot override it.
- The loop works on a local copy of the conversation; tool traffic never enters the shared
  ``messages`` channel. Results are returned as structured data for the caller to store.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import structlog
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.prebuilt import ToolNode

from orchestration.state import AgentState

log = structlog.get_logger(__name__)

DEFAULT_MAX_ROUNDS = 3
DEFAULT_MAX_CALLS_PER_ROUND = 2


@dataclass
class ToolOutput:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class ToolLoopResult:
    outputs: list[ToolOutput] = field(default_factory=list)
    final_text: str = ""
    rounds: int = 0
    exhausted: bool = False  # the model still wanted tools when the round budget ran out


def _parse_tool_result(message: ToolMessage) -> dict[str, Any]:
    content = message.content
    if isinstance(content, dict):
        return content
    try:
        parsed = json.loads(content) if isinstance(content, str) else None
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    return {"error": "The tool returned an unexpected result."}


async def run_tool_loop(
    *,
    prompt: ChatPromptTemplate,
    llm_with_tools: Any,
    tools: list[BaseTool],
    state: AgentState,
    config: RunnableConfig,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_calls_per_round: int = DEFAULT_MAX_CALLS_PER_ROUND,
) -> ToolLoopResult:
    """Run model -> tools -> model ... until the model answers or the budget is spent."""
    chain = prompt | llm_with_tools
    tool_node = ToolNode(tools, handle_tool_errors=True)
    conversation: list[AnyMessage] = list(state.get("messages", []))
    injected = {"user_id": state.get("user_id", "")}
    result = ToolLoopResult()

    for round_index in range(max_rounds + 1):
        ai: AIMessage = await chain.ainvoke({"messages": conversation}, config)
        if not ai.tool_calls:
            content = ai.content
            result.final_text = content if isinstance(content, str) else ""
            return result
        if round_index == max_rounds:
            result.exhausted = True
            log.warning("tool_loop.round_budget_exhausted", rounds=max_rounds)
            return result

        capped = ai.model_copy(update={"tool_calls": ai.tool_calls[:max_calls_per_round]})
        conversation.append(capped)
        tool_state = {"messages": conversation, **injected}
        responses = await tool_node.ainvoke(tool_state, config)
        tool_messages: list[ToolMessage] = list(responses["messages"])
        conversation.extend(tool_messages)
        result.rounds += 1

        by_id = {call["id"]: call for call in capped.tool_calls}
        for message in tool_messages:
            call = by_id.get(message.tool_call_id, {})
            result.outputs.append(
                ToolOutput(
                    name=str(call.get("name", message.name or "")),
                    args=dict(call.get("args", {})),
                    result=_parse_tool_result(message),
                )
            )
    return result
