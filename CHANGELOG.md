# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-27

### Added
- Initial public release
- Enterprise HR/IT multi-agent copilot
- LangGraph supervisor with 3 specialists (Retrieval, Code, Automation)
- RAG over pgvector with hybrid search and reranking
- SQL tool on Supabase (read-only role)
- IT support ticket creation via outbound webhook (HITL)
- Input/output guardrails with PII redaction
- Prompt injection defenses
- FastAPI with auth and rate limiting
- Redis for cache and session state
- LangSmith tracing and golden dataset
- LLM-as-judge evaluations
- Docker support
- GitHub Actions CI (pytest, ruff, mypy)
- LICENSE, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY

### Changed
- N/A

### Deprecated
- N/A

### Removed
- N/A

### Fixed
- N/A

### Security
- PII redacted before any text reaches the LLM
- SQL tool uses read-only role and parameterized queries
- Sandbox runs with no network and strict resource limits
- Secrets from environment variables only