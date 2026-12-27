"""API schema validation (Pydantic V2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.schemas.request_models import (
    ApprovalDecision,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ScheduledRunRequest,
    StreamEvent,
    TicketOut,
    TicketWebhookEvent,
)


def make(**overrides: object) -> ChatRequest:
    return ChatRequest.model_validate({"message": "hello", "user_id": "emp-1", **overrides})


class TestChatRequest:
    def test_defaults(self) -> None:
        req = make()
        assert req.stream is True
        assert len(req.session_id) >= 8  # generated

    def test_session_ids_are_unique(self) -> None:
        assert make().session_id != make().session_id

    @pytest.mark.parametrize("message", ["", "   ", "\n\t"])
    def test_blank_message_rejected(self, message: str) -> None:
        with pytest.raises(ValidationError):
            make(message=message)

    def test_message_length_limit(self) -> None:
        assert make(message="x" * 4000)
        with pytest.raises(ValidationError):
            make(message="x" * 4001)

    def test_unknown_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            make(is_admin=True)

    @pytest.mark.parametrize("session_id", ["short", "has space here", "semi;colon-id", "x" * 129])
    def test_bad_session_ids(self, session_id: str) -> None:
        with pytest.raises(ValidationError):
            make(session_id=session_id)

    @pytest.mark.parametrize("user_id", ["", "a b", "x;DROP", "a/b"])
    def test_bad_user_ids(self, user_id: str) -> None:
        with pytest.raises(ValidationError):
            make(user_id=user_id)

    def test_message_is_stripped(self) -> None:
        assert make(message="  hi  ").message == "hi"


class TestResponses:
    def test_chat_response_defaults(self) -> None:
        r = ChatResponse(session_id="s" * 8, answer="ok")
        assert r.sources == [] and r.ticket is None and r.requires_approval is False

    def test_ticket_id_optional_for_drafts(self) -> None:
        t = TicketOut(title="VPN down", status="draft")
        assert t.ticket_id is None and t.priority == "medium"

    def test_ticket_priority_validated(self) -> None:
        with pytest.raises(ValidationError):
            TicketOut(title="x", priority="urgent!!")

    def test_stream_event_kinds(self) -> None:
        assert StreamEvent(event="token", data="hi").event == "token"
        with pytest.raises(ValidationError):
            StreamEvent(event="shout", data="hi")

    def test_health_status_values(self) -> None:
        assert HealthResponse().status == "ok"
        with pytest.raises(ValidationError):
            HealthResponse(status="great")


class TestApprovalsAndWebhooks:
    def test_approval_decision(self) -> None:
        d = ApprovalDecision(session_id="s" * 8, approved=True, reviewer="alice")
        assert d.comment is None
        with pytest.raises(ValidationError):
            ApprovalDecision(session_id="s" * 8, approved=True, reviewer="")

    def test_webhook_event_accepts_extra_fields(self) -> None:
        event = TicketWebhookEvent.model_validate(
            {
                "event_type": "ticket.resolved",
                "ticket_id": "INC-1",
                "status": "resolved",
                "vendor_field": 1,
            }
        )
        assert event.ticket_id == "INC-1"

    def test_webhook_event_type_validated(self) -> None:
        with pytest.raises(ValidationError):
            TicketWebhookEvent.model_validate(
                {"event_type": "nope", "ticket_id": "1", "status": "x"}
            )

    def test_scheduled_run(self) -> None:
        assert ScheduledRunRequest(job_name="nightly", user_id="svc", prompt="p")
        with pytest.raises(ValidationError):
            ScheduledRunRequest(job_name="", user_id="svc", prompt="p")
