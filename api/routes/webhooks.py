"""Automation endpoints: inbound ticket webhook, triggered background runs, cron scheduler.

- ``POST /webhooks/tickets``       status callbacks from the ticketing system (HMAC-signed).
- ``POST /webhooks/scheduled-run`` external schedulers (k8s CronJob, pg_cron...) trigger a
                                   background agent run (employee API key required).
- ``build_scheduler``              in-process cron jobs from the SCHEDULED_JOBS env var.

Background runs go through the same guardrails and HITL gate as chat: a job that drafts a
high-priority ticket stops and waits for a reviewer. Logs never contain prompts or answers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from typing import TYPE_CHECKING, Annotated, Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from api.middleware.auth import Principal, authenticated_client
from api.routes.chat import get_runtime
from api.schemas.request_models import EmployeeId, ScheduledRunRequest, TicketWebhookEvent
from orchestration.graph import GraphRuntime

if TYPE_CHECKING:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from redis.asyncio import Redis

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/webhooks", tags=["webhooks"])

MAX_WEBHOOK_BYTES = 64 * 1024
TICKET_STATUS_TTL_SECONDS = 30 * 24 * 3600


# ───────────────────────── Inbound ticket webhook ─────────────────────────
def verify_signature(secret: str, body: bytes, signature: str | None) -> bool:
    """HMAC-SHA256 over the raw body, hex digest (an optional ``sha256=`` prefix is accepted)."""
    if not signature:
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.removeprefix("sha256="))


@router.post("/tickets", status_code=status.HTTP_202_ACCEPTED)
async def ticket_webhook(
    request: Request,
    x_signature_sha256: Annotated[str | None, Header()] = None,
) -> dict[str, str]:
    """Receive a ticket status update from the ticketing system."""
    secret = os.getenv("INBOUND_WEBHOOK_SECRET", "")
    if not secret:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Webhook is not configured.")

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_WEBHOOK_BYTES:
        raise HTTPException(413, "Payload too large.")
    body = await request.body()
    if len(body) > MAX_WEBHOOK_BYTES:
        raise HTTPException(413, "Payload too large.")

    if not verify_signature(secret, body, x_signature_sha256):
        log.warning("webhook.bad_signature", path="/webhooks/tickets")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid signature.")

    try:
        event = TicketWebhookEvent.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "Invalid event payload.") from None

    runtime: GraphRuntime | None = getattr(request.app.state, "runtime", None)
    redis: Redis | None = runtime.redis if runtime else None
    if redis is not None:
        value = json.dumps(
            {"status": event.status, "event_type": event.event_type, "updated_at": time.time()}
        )
        try:
            await redis.set(f"ticket:{event.ticket_id}", value, ex=TICKET_STATUS_TTL_SECONDS)
        except Exception:
            log.warning("webhook.store_failed", exc_info=True)

    log.info("webhook.ticket_event", ticket_id=event.ticket_id, event_type=event.event_type)
    return {"status": "accepted"}


# ───────────────────────── Background runs ─────────────────────────
async def acquire_cron_lock(redis: Redis | None, job_name: str) -> bool:
    """One run per job per minute across replicas. Without Redis, run (single instance)."""
    if redis is None:
        return True
    try:
        key = f"lock:cron:{job_name}:{int(time.time() // 60)}"
        return bool(await redis.set(key, "1", nx=True, ex=120))
    except Exception:
        log.warning("cron.lock_failed_running_anyway", exc_info=True)
        return True


async def run_background_job(
    runtime: GraphRuntime, job: ScheduledRunRequest, *, source: str
) -> None:
    """Execute one agent turn in the background and log a content-free summary."""
    session_id = f"job-{uuid4().hex}"
    try:
        result = await runtime.run_turn(
            session_id=session_id, user_id=job.user_id, message=job.prompt
        )
    except Exception:
        log.exception("job.failed", job=job.job_name, source=source)
        return
    log.info(
        "job.completed",
        job=job.job_name,
        source=source,
        session_id=session_id,
        agents=result.agent_trace,
        blocked=result.blocked,
        requires_approval=result.requires_approval,
        llm_fallback_used=result.llm_fallback_used,
    )


@router.post("/scheduled-run", status_code=status.HTTP_202_ACCEPTED)
async def scheduled_run(
    body: ScheduledRunRequest,
    background: BackgroundTasks,
    principal: Principal = Depends(authenticated_client),
    runtime: GraphRuntime = Depends(get_runtime),
) -> dict[str, str]:
    """Trigger a background agent run (returns immediately)."""
    log.info("job.accepted", job=body.job_name, client=principal.name)
    background.add_task(run_background_job, runtime, body, source="webhook")
    return {"status": "accepted", "job_name": body.job_name}


# ───────────────────────── Cron scheduler ─────────────────────────
class CronJobConfig(BaseModel):
    """One entry of the SCHEDULED_JOBS env var (JSON list)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[\w\-]+$")
    cron: str = Field(..., description="5-field crontab expression, evaluated in UTC")
    user_id: EmployeeId
    prompt: str = Field(..., min_length=1, max_length=4000)


def load_cron_jobs() -> list[CronJobConfig]:
    raw = os.getenv("SCHEDULED_JOBS", "").strip()
    if not raw:
        return []
    return TypeAdapter(list[CronJobConfig]).validate_python(json.loads(raw))


async def _run_scheduled(runtime: GraphRuntime, job: CronJobConfig) -> None:
    if not await acquire_cron_lock(runtime.redis, job.name):
        log.info("cron.skipped_other_replica_has_lock", job=job.name)
        return
    await run_background_job(
        runtime,
        ScheduledRunRequest(job_name=job.name, user_id=job.user_id, prompt=job.prompt),
        source="cron",
    )


def build_scheduler(runtime: GraphRuntime) -> AsyncIOScheduler | None:
    """Create the cron scheduler from SCHEDULED_JOBS (None when no jobs are configured).

    Invalid JSON, fields or cron expressions raise, so a bad schedule fails at startup.
    """
    jobs = load_cron_jobs()
    if not jobs:
        return None
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = AsyncIOScheduler(timezone="UTC")
    for job in jobs:
        scheduler.add_job(
            _run_scheduled,
            CronTrigger.from_crontab(job.cron, timezone="UTC"),
            args=[runtime, job],
            id=job.name,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=300,
        )
    log.info("cron.scheduler_built", jobs=[j.name for j in jobs])
    return scheduler


__all__: list[Any] = ["build_scheduler", "router", "run_background_job", "verify_signature"]
