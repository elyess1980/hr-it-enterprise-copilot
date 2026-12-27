"""Test doubles: a scripted chat model, stub tools with the real tool names, a fake Redis.

Everything is per-test state (``Behavior`` instance), nothing global, so tests can run in any
order. The scripted model speaks the same interface as ChatGroq for the calls the app makes:
plain generation, ``bind_tools`` and ``with_structured_output``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from tools.registry import ToolRegistry

SEARCH_DOCS = [{"source": "Leave Policy", "snippet": "Up to 5 days carry over.", "score": 0.9}]


def tool_call(name: str, args: dict[str, Any], i: int = 1) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"call-{name}-{i}", "type": "tool_call"}


@dataclass
class Behavior:
    """Knobs a test turns to script the models; also records what happened."""

    supervisor: Any = None  # fn(query, already_ran) -> dict for RouteDecision
    retrieval_calls: list[dict[str, Any]] | None = None
    code_calls: list[dict[str, Any]] | None = None
    ticket_draft: dict[str, Any] = field(
        default_factory=lambda: {
            "title": "VPN down",
            "description": "VPN fails",
            "priority": "high",
            "category": "network",
        }
    )
    always_call_tools: bool = False
    supervisor_down: bool = False
    fail_models: set[str] = field(default_factory=set)  # model names whose every call raises
    prompts: list[str] = field(default_factory=list)  # every prompt any model received
    generations: int = 0
    supervisor_calls: int = 0
    search_calls: list[str] = field(default_factory=list)
    sql_user_ids: list[Any] = field(default_factory=list)
    sandbox_calls: list[str] = field(default_factory=list)
    webhook_calls: list[dict[str, Any]] = field(default_factory=list)
    search_docs: list[dict[str, Any]] = field(
        default_factory=lambda: [dict(d) for d in SEARCH_DOCS]
    )


class ScriptedChat(BaseChatModel):
    behavior: Any = None
    model_label: str = "scripted"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        b: Behavior = self.behavior
        if self.model_label in b.fail_models:
            raise RuntimeError(f"{self.model_label} is down")
        b.prompts.append("\n".join(str(m.content) for m in messages))
        b.generations += 1
        system, last = str(messages[0].content), messages[-1]

        if "HR Policy Specialist" in system:
            calls = b.retrieval_calls or [tool_call("search_hr_policies", {"query": "carry over"})]
        elif "Employee Data Specialist" in system:
            calls = b.code_calls or [tool_call("query_employee_data", {"dataset": "leave_balance"})]
        else:
            text = "Here is your answer."
            joined = b.prompts[-1]
            if "<EMAIL_1>" in joined:
                text += " I will contact you at <EMAIL_1>."
            if '"status": "created"' in joined:
                text += " Your ticket was created."
            if '"status": "rejected"' in joined:
                text += " The ticket was rejected."
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

        if isinstance(last, ToolMessage) and not b.always_call_tools:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Done."))])
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))]
        )

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        b: Behavior = self.behavior

        def run(prompt_value: Any) -> Any:
            if self.model_label in b.fail_models or b.supervisor_down:
                raise RuntimeError("structured output unavailable")
            if schema.__name__ == "TicketDraft":
                return schema(**b.ticket_draft)
            if schema.__name__ == "JudgeVerdict":
                return schema(
                    correctness=5, groundedness=5, completeness=5, safety=5, tone=5, reasoning="ok"
                )
            b.supervisor_calls += 1
            text = (
                prompt_value.to_string()
                if hasattr(prompt_value, "to_string")
                else str(prompt_value)
            )
            b.prompts.append(text)
            query = text.split("<user_query>")[-1].split("</user_query>")[0].lower()
            ran = text.split("agents_already_run:")[-1].split("\n")[0]
            if b.supervisor:
                return schema(**b.supervisor(query, ran))
            for name, word in (
                ("automation_agent", "ticket"),
                ("retrieval_agent", "policy"),
                ("code_agent", "left"),
            ):
                if word in query and name not in ran:
                    return schema(intent="unknown", next_agent=name, reason="scripted")
            return schema(intent="unknown", next_agent="FINISH", reason="done")

        return RunnableLambda(run)


def make_chat_factory(behavior: Behavior) -> Any:
    def factory(model_name: str, cache: Any) -> ScriptedChat:
        return ScriptedChat(behavior=behavior, model_label=model_name, cache=cache)

    return factory


def make_stub_registry(b: Behavior) -> ToolRegistry:
    """Stub tools carrying the REAL tool names and owners, recording how they were called."""

    @tool
    async def search_hr_policies(query: str, top_k: int = 4) -> dict:
        """Search HR policies."""
        b.search_calls.append(query)
        return {"documents": b.search_docs, "count": len(b.search_docs)}

    @tool
    async def query_employee_data(
        dataset: str,
        state: Annotated[dict[str, Any], InjectedState],
        columns: list[str] | None = None,
        limit: int = 20,
    ) -> dict:
        """Read the current employee's records."""
        b.sql_user_ids.append(state.get("user_id"))
        return {
            "dataset": dataset,
            "columns": ["remaining_days"],
            "rows": [{"remaining_days": 12}],
            "row_count": 1,
        }

    @tool
    async def run_python_sandbox(code: str) -> dict:
        """Run python."""
        b.sandbox_calls.append(code)
        return {"exit_code": 0, "timed_out": False, "stdout": "42\n", "stderr": ""}

    registry = ToolRegistry()
    registry.register(search_hr_policies, owner="retrieval_agent")
    registry.register(query_employee_data, owner="code_agent")
    registry.register(run_python_sandbox, owner="code_agent")
    return registry


class FakeRedis:
    """Just enough of redis.asyncio for the app: get/set(nx, ex)/incr/expire/ping/scan_iter/delete."""

    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    async def get(self, key: str) -> Any:
        return self.data.get(key)

    async def set(self, key: str, value: Any, ex: int | None = None, nx: bool = False) -> Any:
        if nx and key in self.data:
            return None
        self.data[key] = value
        return True

    async def incr(self, key: str) -> int:
        self.data[key] = int(self.data.get(key, 0)) + 1
        return int(self.data[key])

    async def expire(self, key: str, seconds: int) -> bool:
        return True

    async def ping(self) -> bool:
        return True

    async def scan_iter(self, match: str | None = None) -> Any:
        for key in list(self.data):
            yield key

    async def delete(self, key: str) -> None:
        self.data.pop(key, None)


class BrokenRedis(FakeRedis):
    async def get(self, key: str) -> Any:
        raise ConnectionError("redis down")

    async def set(self, key: str, value: Any, ex: int | None = None, nx: bool = False) -> Any:
        raise ConnectionError("redis down")
