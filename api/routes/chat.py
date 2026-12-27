"""Chat endpoints: answers (JSON or Server-Sent Events) and human approvals (HITL).

SSE frames carry JSON in ``data``: ``agent`` (node name), ``token`` (text chunk of the
guarded answer), ``sources``, ``approval_required`` (ticket draft), ``done`` and ``error``.
Failures that can be detected before the first byte (wrong session owner, pending approval)
are returned as proper HTTP errors even in streaming mode.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator
from typing import Annotated, Any, NoReturn

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from sse_starlette.sse import EventSourceResponse

from api.middleware.auth import Principal, authenticated_client, authenticated_reviewer
from api.schemas.request_models import (
    ApprovalDecision,
    ChatRequest,
    ChatResponse,
    SourceDocument,
    TicketOut,
)
from orchestration.graph import (
    GraphRuntime,
    NoPendingApprovalError,
    PendingApprovalError,
    SessionOwnershipError,
    TurnResult,
)

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])

CHAT_TIMEOUT_SECONDS = float(os.getenv("CHAT_TIMEOUT_SECONDS", "120"))
GENERIC_ERROR = "Something went wrong. Please try again, or contact HR or the IT service desk."

SessionPath = Annotated[str, Path(min_length=8, max_length=128, pattern=r"^[\w\-]+$")]


def get_runtime(request: Request) -> GraphRuntime:
    runtime: GraphRuntime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The service is starting up.")
    return runtime


def _raise_http(exc: Exception) -> NoReturn:
    """Translate runtime errors into HTTP errors without leaking internals."""
    if isinstance(exc, SessionOwnershipError):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This session belongs to another employee.")
    if isinstance(exc, PendingApprovalError):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "This session is waiting for a reviewer's decision."
        )
    if isinstance(exc, NoPendingApprovalError):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No approval is pending for this session.")
    if isinstance(exc, TimeoutError):
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, "The request took too long.")
    log.error("chat.unhandled_error", error=type(exc).__name__, exc_info=exc)
    raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, GENERIC_ERROR)


def _ticket_out(ticket: dict[str, Any] | None) -> TicketOut | None:
    if not ticket:
        return None
    return TicketOut(
        ticket_id=ticket.get("ticket_id"),
        title=str(ticket.get("title", "")),
        description=ticket.get("description"),
        priority=ticket.get("priority", "medium"),
        category=ticket.get("category"),
        status=str(ticket.get("status", "draft")),
    )


def _to_response(result: TurnResult) -> ChatResponse:
    return ChatResponse(
        session_id=result.session_id,
        answer=result.answer,
        agent_trace=result.agent_trace,
        sources=[
            SourceDocument(
                source=str(d.get("source", "unknown")),
                snippet=str(d.get("snippet", "")),
                score=d.get("score"),
            )
            for d in result.sources
        ],
        ticket=_ticket_out(result.ticket),
        requires_approval=result.requires_approval,
        llm_fallback_used=result.llm_fallback_used,
    )


def _frame(event: dict[str, Any]) -> dict[str, str]:
    return {"event": str(event["event"]), "data": json.dumps(event.get("data"), default=str)}


async def _sse_frames(
    first: dict[str, Any], events: AsyncIterator[dict[str, Any]]
) -> AsyncIterator[dict[str, str]]:
    try:
        async with asyncio.timeout(CHAT_TIMEOUT_SECONDS):
            yield _frame(first)
            async for event in events:
                yield _frame(event)
    except TimeoutError:
        yield _frame({"event": "error", "data": "The request took too long."})
    except Exception:
        log.exception("chat.stream_failed")
        yield _frame({"event": "error", "data": GENERIC_ERROR})
    finally:
        await events.aclose()  # type: ignore[attr-defined]


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    principal: Principal = Depends(authenticated_client),
    runtime: GraphRuntime = Depends(get_runtime),
) -> Any:
    """Ask a question. ``stream=true`` (default) answers with Server-Sent Events."""
    log.info(
        "chat.request",
        client=principal.name,
        session_id=body.session_id,
        user_hash=hashlib.sha256(body.user_id.encode()).hexdigest()[:12],
        stream=body.stream,
    )

    if body.stream:
        events = runtime.stream_turn(
            session_id=body.session_id, user_id=body.user_id, message=body.message
        )
        try:
            # Pre-flight: pulling the first event runs ownership/pending checks and the input
            # guardrails, so those failures become HTTP errors instead of a broken stream.
            async with asyncio.timeout(CHAT_TIMEOUT_SECONDS):
                first = await anext(events)
        except StopAsyncIteration:
            return EventSourceResponse(_empty())
        except Exception as exc:
            await events.aclose()  # type: ignore[attr-defined]
            _raise_http(exc)
        return EventSourceResponse(
            _sse_frames(first, events),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        async with asyncio.timeout(CHAT_TIMEOUT_SECONDS):
            result = await runtime.run_turn(
                session_id=body.session_id, user_id=body.user_id, message=body.message
            )
    except Exception as exc:
        _raise_http(exc)
    return _to_response(result)


async def _empty() -> AsyncIterator[dict[str, str]]:
    return
    yield  # pragma: no cover  (makes this an async generator)


# ───────────────────────── Human-in-the-loop approvals ─────────────────────────
@router.get("/approvals/{session_id}", response_model=TicketOut)
async def pending_approval(
    session_id: SessionPath,
    _reviewer: Principal = Depends(authenticated_reviewer),
    runtime: GraphRuntime = Depends(get_runtime),
) -> Any:
    """The ticket draft waiting for a decision in this session (reviewers only)."""
    ticket = await runtime.pending_ticket(session_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No approval is pending for this session.")
    return _ticket_out(ticket)


@router.post("/approvals", response_model=ChatResponse)
async def decide_approval(
    body: ApprovalDecision,
    reviewer: Principal = Depends(authenticated_reviewer),
    runtime: GraphRuntime = Depends(get_runtime),
) -> Any:
    """Approve or reject a pending ticket and resume the run (reviewers only).

    The recorded reviewer is the key's label; ``body.reviewer`` is ignored on purpose.
    """
    log.info(
        "approval.decision",
        session_id=body.session_id,
        approved=body.approved,
        reviewer=reviewer.name,
        reviewer_field_ignored=body.reviewer != reviewer.name,
    )
    try:
        async with asyncio.timeout(CHAT_TIMEOUT_SECONDS):
            result = await runtime.resume_after_review(
                body.session_id,
                approved=body.approved,
                reviewer=reviewer.name,
                comment=body.comment,
            )
    except Exception as exc:
        _raise_http(exc)
    return _to_response(result)
