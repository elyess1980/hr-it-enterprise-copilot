# HR-IT-Enterprise-Copilot

An enterprise-grade multi-agent system that answers employee HR and IT questions. A LangGraph **supervisor** routes each query to one of three single-responsibility specialists:

| Agent | Responsibility | Data source |
|---|---|---|
| **Retrieval Agent** | HR policy questions (vacations, benefits) | RAG over pgvector (hybrid search + reranking) |
| **Code Agent** | Employee data (e.g. remaining leave balance) | SQL tool on Supabase (read-only) |
| **Automation Agent** | Creates IT support tickets | Outbound webhook |

Security first: PII is redacted **before** any text reaches the LLM, inputs pass prompt-injection defenses, and sensitive actions can pause for human approval (HITL).

## Architecture at a glance

```
Client ──► FastAPI (auth, rate limit, streaming)
              │
              ▼
        Input guardrails (injection defense, PII redaction)
              │
              ▼
        LangGraph supervisor ──► Retrieval Agent ──► RAG tool
              │                ├► Code Agent ────► SQL tool / sandbox
              │                └► Automation Agent ► Webhook (interrupt_before = HITL)
              ▼
        Output guardrails ──► Streamed response
```

- **LLM:** Groq via `langchain-groq`, primary `llama3-70b-8192`, with automatic fallback to a secondary model.
- **Persistence:** Supabase (PostgreSQL + pgvector) for both the LangGraph `PostgresSaver` checkpointer and the vector store.
- **Cache / sessions:** Redis (prompt cache, active session state, rate limiting).
- **Observability:** LangSmith tracing, golden dataset, LLM-as-judge evals.

## Quick start

```bash
# 1. Install uv: https://docs.astral.sh/uv/
uv sync --all-extras

# 2. Configure
cp .env.example .env   # fill in GROQ_API_KEY, SUPABASE_URL, REDIS_URL, LANGCHAIN_API_KEY

# 3. Run locally
uv run uvicorn api.main:app --reload

# 4. Or with Docker (API + Redis; Supabase is external)
docker compose up --build -d
curl localhost:8000/health
```

### Ingest policy documents

```bash
uv run python -m tools.ingestion_pipeline setup                  # pgvector ext, tables, HNSW index
uv run python -m tools.ingestion_pipeline ingest ./policies --prune
# or in Docker:
docker compose --profile tools run --rm ingest ingest /policies --prune
```

### Evals

```bash
uv run python -m evals.suites.llm_as_judge --min-pass-rate 0.8   # reports in evals/reports/
```

## Project layout

See `CLAUDE.md` for the conventions and `docs/architecture.md` for the 13-layer mapping.

```
agents/          Orchestrator + specialist agents
tools/           Tool registry, SQL/RAG/sandbox tools, ingestion pipeline
mcp_servers/     Example MCP server
orchestration/   LangGraph graph, shared state, router
prompts/         Prompt library
api/             FastAPI routes, schemas, auth middleware
governance/      rules.yaml policies and guardrails
evals/           Golden dataset, LLM-as-judge, reports
tests/           Unit and integration tests
```

## Testing

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

See `docs/architecture.md` for the lifecycle, security model, limitations and production checklist.

## Security notes

- Never commit `.env`. Use secrets management in production.
- The SQL tool must use a **read-only** database role and parameterized queries.
- The code sandbox runs with no network and strict resource limits.
