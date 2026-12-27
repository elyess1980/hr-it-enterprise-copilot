"""Run the REAL supervisor chain once and print the full error if it fails.

uv run --env-file .env python scripts_check_supervisor.py
"""

import asyncio
import os
import traceback

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")  # silence LangSmith noise for this test

from agents.orchestrator.agent import RouteDecision  # noqa: E402
from orchestration.graph import ModelRouter  # noqa: E402
from prompts.library.supervisor_prompt import SUPERVISOR_ROUTING_PROMPT  # noqa: E402

REPEAT = 3  # the gpt-oss failure is intermittent, so each question is asked several times
QUESTIONS = [
    "What is the vacation policy?",
    "How many vacation days do I have left?",
    "My laptop will not boot, please open a ticket.",
]


async def main() -> None:
    router = ModelRouter.from_env()
    print("primary :", router.primary_model, "| fallback:", router.fallback_model)
    for label, model in (("primary", router.primary_model), ("fallback", router.fallback_model)):
        llm = router._factory(model, False)
        chain = SUPERVISOR_ROUTING_PROMPT | llm.with_structured_output(
            RouteDecision, method=os.getenv("LLM_STRUCTURED_METHOD", "json_schema")
        )
        for q in [q for q in QUESTIONS for _ in range(REPEAT)]:
            print(f"\n--- {label} | {q}")
            try:
                result = await chain.ainvoke(
                    {
                        "history": [],
                        "redacted_query": q,
                        "agent_trace": [],
                        "iteration_count": 1,
                        "max_iterations": 5,
                        "findings": "nothing yet",
                    }
                )
                print("OK  :", result)
            except Exception as exc:
                print("FAILED:", type(exc).__name__, "-", str(exc)[:600])
                traceback.print_exc(limit=-6)


asyncio.run(main())