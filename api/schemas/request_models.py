"""Pydantic V2 request/response schemas for the HR-IT-Enterprise-Copilot API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

MAX_MESSAGE_CHARS = 4000

SessionId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=8, max_length=128, pattern=r"^[\w\-]+$"),
]
EmployeeId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[\w\-.@]+$"),
]


class APIModel(BaseModel):
    """Base model: strict by default, no unknown fields accepted."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ───────────────────────── Chat ─────────────────────────
class ChatRequest(APIModel):
    """Incoming chat message from an employee."""

    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: SessionId = Field(default_factory=lambda: uuid4().hex)
    user_id: EmployeeId = Field(..., description="Authenticated employee identifier")
    stream: bool = Field(default=True, description="Stream the answer via Server-Sent Events")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v


class SourceDocument(APIModel):
    """A retrieved policy chunk cited in an answer."""

    source: str
    snippet: str
    score: float | None = None


class TicketOut(APIModel):
    ticket_id: str | None = None  # absent until the ticketing system assigns one
    title: str
    description: str | None = None
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    category: str | None = None
    status: str = "created"  # draft | created | failed | rejected | not_approved


class ChatResponse(APIModel):
    """Non-streaming chat answer."""

    session_id: str
    answer: str
    agent_trace: list[str] = Field(default_factory=list)
    sources: list[SourceDocument] = Field(default_factory=list)
    ticket: TicketOut | None = None
    requires_approval: bool = False
    llm_fallback_used: bool = False
    created_at: datetime = Field(default_factory=datetime.now)


class StreamEvent(APIModel):
    """One Server-Sent Event frame emitted while streaming."""

    event: Literal["agent", "token", "sources", "approval_required", "done", "error"]
    data: str | dict[str, Any] | list[Any] | None = None


# ───────────────────────── HITL ─────────────────────────
class ApprovalDecision(APIModel):
    """Human reviewer decision resuming an interrupted graph run."""

    session_id: SessionId
    approved: bool
    reviewer: str = Field(..., min_length=1, max_length=128)
    comment: str | None = Field(default=None, max_length=1000)


# ───────────────────────── Webhooks ─────────────────────────
class TicketWebhookEvent(APIModel):
    """Inbound callback from the ticketing system (status updates)."""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    event_type: Literal["ticket.updated", "ticket.resolved", "ticket.closed"]
    ticket_id: str = Field(..., min_length=1, max_length=64)
    status: str
    occurred_at: datetime | None = None


class ScheduledRunRequest(APIModel):
    """Trigger a background agent run (cron / webhook)."""

    job_name: str = Field(..., min_length=1, max_length=64)
    user_id: EmployeeId
    prompt: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)


# ───────────────────────── Misc ─────────────────────────
class HealthResponse(APIModel):
    status: Literal["ok", "degraded"] = "ok"
    version: str = "0.1.0"
    dependencies: dict[str, bool] = Field(default_factory=dict)


class ErrorResponse(APIModel):
    detail: str
    code: str | None = None
