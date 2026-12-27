"""Central tool registry enforcing Single Responsibility.

Every tool has exactly one owning agent. ``tools_for(agent)`` is the only way agents obtain
tools, and ``get(name, agent=...)`` refuses cross-agent access.

The Automation Agent has no tool registered yet: its ticket-creation webhook is a
side-effecting action that goes through the HITL gate and is wired in with the graph.
"""

from __future__ import annotations

from functools import lru_cache
from typing import get_args

from langchain_core.tools import BaseTool

from orchestration.state import AgentName

VALID_AGENTS: tuple[str, ...] = get_args(AgentName)


class ToolRegistry:
    """Maps tools to the single agent that owns them."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._owners: dict[str, str] = {}

    def register(self, tool: BaseTool, *, owner: str) -> None:
        if owner not in VALID_AGENTS:
            raise ValueError(f"Unknown agent '{owner}'. Valid agents: {VALID_AGENTS}")
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered to '{self._owners[tool.name]}'. "
                "A tool belongs to exactly one agent."
            )
        self._tools[tool.name] = tool
        self._owners[tool.name] = owner

    def tools_for(self, agent: str) -> list[BaseTool]:
        if agent not in VALID_AGENTS:
            raise ValueError(f"Unknown agent '{agent}'. Valid agents: {VALID_AGENTS}")
        return [t for name, t in self._tools.items() if self._owners[name] == agent]

    def get(self, name: str, *, agent: str | None = None) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool '{name}'")
        if agent is not None and self._owners[name] != agent:
            raise PermissionError(
                f"Agent '{agent}' may not use tool '{name}' (owned by '{self._owners[name]}')"
            )
        return self._tools[name]

    def owner_of(self, name: str) -> str:
        return self._owners[name]

    def describe(self) -> dict[str, list[str]]:
        """Agent -> tool names; useful for docs, logging and tests."""
        return {agent: [t.name for t in self.tools_for(agent)] for agent in VALID_AGENTS}


def build_default_registry() -> ToolRegistry:
    """Create the registry with the platform's built-in tools."""
    from tools.definitions.rag_tool import search_hr_policies
    from tools.definitions.sandbox_tool import run_python_sandbox
    from tools.definitions.sql_tool import query_employee_data

    registry = ToolRegistry()
    registry.register(search_hr_policies, owner="retrieval_agent")
    registry.register(query_employee_data, owner="code_agent")
    registry.register(run_python_sandbox, owner="code_agent")
    return registry


@lru_cache(maxsize=1)
def get_registry() -> ToolRegistry:
    """Process-wide registry (built once)."""
    return build_default_registry()
