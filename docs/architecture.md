# Architecture: HR-IT-Enterprise-Copilot

A LangGraph **supervisor** routes each employee query to one of three single-responsibility
specialists. PII is redacted before any LLM call; side effects pause for human approval when
policy requires it.

## 1. System overview

```mermaid
flowchart TD
    C[Client] -->|X-API-Key| API[FastAPI: auth, rate limit, SSE]
    API --> IG[input_guard: injection defense + PII redaction]
    IG -->|blocked| FIN
    IG --> SUP[supervisor: structured routing]
    SUP --> RA[retrieval_agent] --> SR[screen_retrieval] --> SUP
    SUP --> CA[code_agent] --> SUP
    SUP --> AA[automation_agent]
    AA -->|needs approval| AG{{approval_gate: interrupt_before}}
    AA -->|no approval needed| CT[create_ticket]
    AG -->|reviewer approves| CT
    AG -->|rejected| FIN
    CT --> FIN[finalize: output guardrails + rehydrate PII]
    SUP -->|done| FIN
    RA -.-> RAG[(pgvector + BM25 + reranker)]
    CA -.-> SQL[(Supabase, read-only role)]
    CA -.-> SBX[python sandbox]
    CT -.-> WH[(IT ticket webhook, HMAC-signed)]
    API -.-> R[(Redis: cache, sessions, rate limit)]
    SUP -.-> PG[(Supabase Postgres: checkpoints, encrypted)]
```

## 2. The 13 layers mapped to files

| # | Layer | Where |
|---|---|---|
| 1 | API / streaming | `api/main.py`, `api/routes/chat.py` (JSON or SSE) |
| 2 | AuthN / rate limiting | `api/middleware/auth.py` |
| 3 | Schemas | `api/schemas/request_models.py` (Pydantic V2) |
| 4 | Input/output guardrails | `governance/guardrails/safety.py`, `governance/policies/rules.yaml` |
| 5 | Orchestration | `orchestration/graph.py`, `router.py`, `state.py` |
| 6 | Supervisor | `agents/orchestrator/agent.py` |
| 7 | Specialists | `agents/specialists/{retrieval,code}_agent/`, automation node in `graph.py` |
| 8 | Tools | `tools/definitions/*`, `tools/registry.py`, `agents/tool_loop.py` |
| 9 | Prompts | `prompts/library/` |
| 10 | Persistence | Supabase checkpointer + pgvector (`orchestration/graph.py`, `tools/rag_tool`) |
| 11 | Cache / sessions | Redis (`RedisPromptCache`, `SessionStore`) |
| 12 | Automation / scheduling | `api/routes/webhooks.py` (ticket callbacks, APScheduler cron) |
| 13 | Evals / tests | `evals/`, `tests/` |

## 3. Request lifecycle

1. `POST /chat` authenticates the key (employee keys only), applies the rate limit, and binds
   `user_id` + `session_id` (session ownership is enforced).
2. **input_guard** normalizes (NFKC, zero-width removal), applies injection rules, then redacts
   PII into stable placeholders (`<EMAIL_1>`). Only `redacted_query` is ever sent to an LLM.
3. **Supervisor** picks `next_agent` via structured output. `router.py` enforces an iteration
   cap and refuses immediate repeats.
4. **Specialists** run a bounded tool loop. Retrieved documents are screened for indirect
   prompt injection before the model sees them.
5. **Automation** drafts a ticket. If `rules.yaml` requires approval (priority high/critical),
   the graph stops at `approval_gate` (`interrupt_before`). A reviewer calls
   `POST /chat/approvals` with a reviewer key; the graph resumes via `aupdate_state` +
   `ainvoke(None)`. Routing after approval fails closed.
6. **finalize** runs output guardrails (prompt-leak markers, secrets, external images/HTML,
   contact allowlist), then rehydrates PII for the owner.
7. If the LLM is unreachable (primary and fallback), the user gets a fixed fallback message
   instead of an error stream.

## 4. Specialists and ownership

| Agent | Owns | Tools |
|---|---|---|
| Retrieval | HR policy documents | `search_hr_policies` (dense + BM25 → RRF → cross-encoder) |
| Code | Employee records + calculations | `query_employee_data`, `run_python_sandbox` |
| Automation | IT tickets | webhook (no LLM tools; structured `TicketDraft`) |

`ToolRegistry` enforces single ownership: a tool cannot be registered to two agents.

## 5. Security model

- **PII**: regex + optional Presidio/spaCy NER (English only); stable placeholders across turns.
- **Injection**: 9+ rules, Unicode normalization, French rule, verb-first exfiltration rule,
  retrieved-document screening.
- **SQL**: the LLM never writes SQL. It selects an allow-listed dataset and columns; queries are
  built with `psycopg.sql`, bound parameters, `user_id` injected from graph state, read-only
  session and role, statement timeout.
- **Sandbox**: AST allow-list, separate `-I` interpreter, empty env, rlimits, audit hook, and
  `unshare --net` when available.
- **Auth**: employee vs reviewer keys (SHA-256 digests, constant-time compare). Fail-closed with
  no keys; production rejects `change-me*` and keys under 24 characters.
- **Webhooks**: HMAC-signed in both directions.
- **Checkpoints**: AES-encrypted (`LANGGRAPH_AES_KEY`, mandatory in production).
- **Cache**: Redis deserialization restricted to an explicit class allow-list.

## 6. Data stores

| Store | Used for |
|---|---|
| Supabase Postgres | LangGraph checkpoints (encrypted), `hr.*` employee tables (read-only role) |
| pgvector (`EMBEDDING_DIM=384`, HNSW cosine) | Policy chunks, deterministic uuid5 ids |
| Redis | Prompt cache, sessions, rate limiting, cron lock (memory fallback where noted) |

## 7. Deployment

- `Dockerfile`: multi-stage, python 3.12-slim, deps from `uv.lock`, **CPU-only torch swapped in**
  (the lock resolves the CUDA build), spaCy + sentence-transformers models baked at build,
  `HF_HUB_OFFLINE=1`, non-root uid 10001, healthcheck on `/health`, 1 worker per container.
- `docker-compose.yml`: `api` + `redis` by default (read-only rootfs, `cap_drop: ALL`,
  `no-new-privileges`, memory/pids limits, API bound to 127.0.0.1). Profiles: `local-db`
  (pgvector Postgres seeded from `seed_hr.sql`) and `tools` (ingestion CLI).
- Put a TLS reverse proxy in front; uvicorn runs with `--proxy-headers`.

## 8. Configuration

All via environment (see `.env.example`). Also supported but not listed there:
`JUDGE_MODEL`, `GRAPH_RECURSION_LIMIT` (25), `GOVERNANCE_RULES_PATH`, `SQL_POOL_MAX_SIZE` (5).

## 9. Decisions and deviations from the original brief

- `slowapi` replaced by a small async fixed-window limiter (Redis + memory fallback).
- `unstructured` dropped; parsers use `pypdf` and the stdlib.
- `mcp>=1.2,<2` pinned (2.x removed `FastMCP`).
- Extra files: `agents/tool_loop.py`, `api/main.py`, `.dockerignore`, `uv.lock`.
- The automation node lives in `orchestration/graph.py` (it has no tools to register).
- The brief asked for `llama3-70b-8192`, which Groq has since retired (verified: it is absent from
  the account's model list). Defaults are now `openai/gpt-oss-120b` (primary) and
  `openai/gpt-oss-20b` (fallback), both confirmed in a live model listing. List current names with
  `Groq().models.list()` and override via `GROQ_PRIMARY_MODEL` / `GROQ_FALLBACK_MODEL`.

## 10. Known limitations

- **Structured output on `gpt-oss`**: with function calling, Groq's `gpt-oss` models intermittently
  call a non-existent tool `json` (HTTP 400 `tool_use_failed`). The router therefore defaults to
  native JSON-schema output (`LLM_STRUCTURED_METHOD`). This was found in live testing, and the
  json_schema default was confirmed with `scripts_check_supervisor.py` (18/18 calls routed
  correctly on both gpt-oss models).
- **Verified live (Windows dev machine, local `pgvector/pgvector:pg16`, real Groq)**: supervisor
  routing, the three-agent paths for policy questions (hybrid search returns the right passage)
  and employee data (SQL tool returned the seeded 12 leave days), the HITL approval flow
  (including a failing ticket webhook), PostgreSQL checkpointer startup, and document ingestion.
  Also verified live: cross-employee isolation, prompt-injection blocking, and PII handling (no
  raw e-mail or phone number in the server log; the real values reach only the ticket webhook);
  the evaluation suite with the real judge model (22/24 on the first full corrected run, the
  remaining cases fixed afterwards; a full 24-case re-run is still to be recorded); and a real
  ticket webhook (webhook.site): nothing was sent while the ticket was a draft, and after a
  reviewer approved it a signed POST arrived (`X-Signature-SHA256`, `Idempotency-Key`,
  `approved_by` set to the reviewer's label).
- **Also verified live, in Docker (Windows, Docker Desktop/WSL2)**: the image builds
  (`docker compose build api`, about 1 hour the first time because of the PyTorch, spaCy and
  Hugging Face downloads), and `api` + `redis` + the local `db` all reach `healthy`. `/health`
  reports `graph=True, redis=True`, the app starts with `APP_ENV=production` (key-length and
  `LANGGRAPH_AES_KEY` checks enforced), and an employee-data question returned the seeded 12
  days. The api container settled at about 1.2 GiB of RAM. The `HMAC-SHA256` signature of the
  webhook body was also recomputed independently and matched.
- **Not yet verified live**: a hosted Supabase project (connection pooler behaviour), SSE
  streaming against Groq, the cron scheduler, and the policy-search, approval and webhook paths
  *inside the container* (they were verified outside Docker).
- **Docker lessons learned (all fixed in the repo)**:
  - Redis must run with `user: redis`: with `cap_drop: [ALL]` the image's root entrypoint cannot
    switch user (`setpriv: setresuid failed`) and crash-loops.
  - Inside the `api` container `127.0.0.1` is the container itself. When the database is the
    compose `db` service, override `SUPABASE_DB_URL` / `SUPABASE_READONLY_DB_URL` to use host
    `db` (see `docker-compose.override.example.yml`).
  - `APP_ENV=production` in compose requires `LANGGRAPH_AES_KEY` and API keys of at least 24
    characters that do not start with `change-me`.
  - Docker Desktop on Windows needs at least about 3 GB of WSL memory for this stack
    (`.wslconfig`: `memory=3GB`). With less, containers thrash the disk and report `unhealthy`.
  - If GitHub is unreachable during the build, `--build-arg SPACY_MODEL_URL=` builds without the
    spaCy model; PII detection then falls back to regexes (no person-name NER).
- Sandbox: Docker's default seccomp usually blocks `unshare --net`, so the sandbox falls back
  to audit-hook-only isolation. Set `SANDBOX_REQUIRE_NETNS=true` to refuse to run without a
  namespace, or run the sandbox in a separate worker (gVisor/Firecracker).
- NER is English-only. BM25 index is in-memory and refreshed about every 5 minutes.
- `mcp_servers/example_server.py` is standalone and not wired to agents.
- `mypy --strict` has not been run.

## 11. Production checklist

- [ ] Strong, unique `API_KEYS` / `REVIEWER_API_KEYS` (>= 24 chars), `LANGGRAPH_AES_KEY` set
- [ ] DB role for `SUPABASE_READONLY_DB_URL` has SELECT-only grants on `hr.*`
- [ ] `hr.*` table/column names match `tools/definitions/sql_tool.py`
- [ ] Run `ingest setup`, then ingest policies; confirm `EMBEDDING_DIM` matches the model
- [ ] Webhook secrets set; ticket endpoint verifies the HMAC
- [ ] TLS reverse proxy, log shipping, LangSmith project configured
- [ ] CI runs `pytest`, `ruff`, and `evals --min-pass-rate`
- [ ] Decide sandbox isolation strategy (see limitations)