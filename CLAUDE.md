# CLAUDE.md: Project Guide for AI Assistants

## Project
HR-IT-Enterprise-Copilot: LangGraph supervisor + 3 specialist agents (Retrieval, Code, Automation) for employee HR/IT queries.

## Stack
Python 3.11+, FastAPI, Pydantic V2, async/await everywhere, LangGraph, langchain-groq, Supabase (Postgres + pgvector), Redis, LangSmith, uv.

## Commands
- Install: `uv sync --all-extras`
- Run API: `uv run uvicorn api.main:app --reload`
- Tests: `uv run pytest`
- Lint/format: `uv run ruff check . && uv run ruff format .`
- Types: `uv run mypy .`
- Evals: `uv run python -m evals.suites.llm_as_judge [--min-pass-rate 0.8]`
- Ingest: `uv run python -m tools.ingestion_pipeline {setup|ingest|list|delete}`
- Docker: `docker compose up --build -d` (profiles: `local-db`, `tools`)

## Architecture rules
1. **Single Responsibility:** each specialist owns exactly one data source. Never give an agent tools from another specialist.
2. **Shared state only:** agents communicate through `orchestration/state.py::AgentState`. No hidden globals.
3. **Explicit handoffs:** the supervisor sets `next_agent`; routing logic lives in `orchestration/router.py`.
4. **Tools** are registered in `tools/registry.py`; definitions live in `tools/definitions/`.
5. **Prompts** live in `prompts/library/`, never inline in agent code.
6. **LLM calls** always go through the Groq client with fallback; do not instantiate models ad hoc.

## Security rules (non-negotiable)
- PII must be redacted **before** any text is sent to an LLM. Raw PII never goes into prompts, logs, or traces.
- All user input passes input guardrails (injection defense) and all output passes output guardrails. Rules come from `governance/policies/rules.yaml`.
- SQL tool: read-only role, parameterized queries, allow-listed tables/columns, and scoped to the authenticated employee.
- Sandbox tool: no network, CPU/memory/time limits.
- Ticket creation (and other side-effecting actions) uses `interrupt_before` for human-in-the-loop approval when policy requires it.
- Secrets come from environment variables only. Never hardcode keys.

## Code conventions
- Type hints on all functions; Pydantic V2 models (`model_validate`, `model_dump`, `ConfigDict`) for all API schemas.
- Async I/O (`httpx.AsyncClient`, async DB drivers). No blocking calls in request handlers.
- Streaming responses use Server-Sent Events.
- Keep modules small and testable; add unit tests in `tests/unit`, API tests in `tests/integration`.
- Ruff for lint and format, line length 100.

## Out of scope
Do not add new agents, data sources, or dependencies without updating `docs/architecture.md` and `pyproject.toml`.
