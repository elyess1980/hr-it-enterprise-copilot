"""API-key authentication, reviewer separation and rate limiting.

Trust model: API keys are issued to TRUSTED front-ends (HR portal, Slack bot, ...) that
authenticate employees themselves and assert the ``user_id``. The SQL tool is scoped by that
id, so never hand an employee-facing key to end users directly.

Separation of duty: employee keys (``API_KEYS``) can chat but never approve; reviewer keys
(``REVIEWER_API_KEYS``) can approve tickets but never chat, so a reviewer cannot read another
employee's data by impersonating them. The reviewer identity recorded on a ticket comes from
the key's label, never from the request body.

Key format (both variables, comma separated): ``label:secret`` or just ``secret``
(plain secrets must not contain ':'). Secrets are compared via SHA-256 digests in constant time.

Rate limiting is a fixed one-minute window per key, kept in Redis (async, shared across
replicas) with an in-memory fallback when Redis is unavailable.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

if TYPE_CHECKING:
    from redis.asyncio import Redis

log = structlog.get_logger(__name__)

API_KEY_HEADER = "X-API-Key"
_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)
MIN_PRODUCTION_SECRET_LENGTH = 24


@dataclass(frozen=True)
class Principal:
    """An authenticated API client (safe to log: contains no secret)."""

    name: str
    key_id: str
    is_reviewer: bool = False


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def _parse_keys(raw: str, *, reviewer: bool, production: bool) -> dict[str, Principal]:
    keys: dict[str, Principal] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        label, sep, secret = entry.partition(":")
        if not sep:
            label, secret = "", entry
        if production and (
            secret.startswith("change-me") or len(secret) < MIN_PRODUCTION_SECRET_LENGTH
        ):
            raise RuntimeError(
                "Refusing to start: an API key is a placeholder or shorter than "
                f"{MIN_PRODUCTION_SECRET_LENGTH} characters (APP_ENV=production)."
            )
        digest = _digest(secret)
        keys[digest] = Principal(
            name=label or f"key-{digest[:8]}", key_id=digest[:12], is_reviewer=reviewer
        )
    return keys


class KeyRegistry:
    """All valid API keys, held as digests."""

    def __init__(self, keys: dict[str, Principal]) -> None:
        self._keys = keys

    @classmethod
    def from_env(cls) -> KeyRegistry:
        production = os.getenv("APP_ENV", "development").lower() == "production"
        keys = _parse_keys(os.getenv("API_KEYS", ""), reviewer=False, production=production)
        keys |= _parse_keys(
            os.getenv("REVIEWER_API_KEYS", ""), reviewer=True, production=production
        )
        if not keys:
            log.warning("auth.no_api_keys_configured_all_requests_will_be_rejected")
        return cls(keys)

    @property
    def empty(self) -> bool:
        return not self._keys

    def authenticate(self, presented: str | None) -> Principal | None:
        if not presented:
            return None
        digest = _digest(presented)
        match: Principal | None = None
        for known, principal in self._keys.items():  # no early exit: constant-time-ish
            if hmac.compare_digest(known, digest):
                match = principal
        return match


def _registry(request: Request) -> KeyRegistry:
    registry: KeyRegistry = request.app.state.auth
    if registry.empty:
        # Fail closed: a deployment without keys must not be open.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication is not configured."
        )
    return registry


def _unauthorized() -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Missing or invalid API key.",
        headers={"WWW-Authenticate": "ApiKey"},
    )


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def require_api_key(
    request: Request, presented: str | None = Depends(_api_key_header)
) -> Principal:
    """Employee-facing endpoints: accepts employee keys only."""
    principal = _registry(request).authenticate(presented)
    if principal is None:
        log.warning("auth.failed", ip=_client_ip(request), path=request.url.path)
        raise _unauthorized()
    if principal.is_reviewer:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Reviewer keys cannot be used here.")
    return principal


async def require_reviewer(
    request: Request, presented: str | None = Depends(_api_key_header)
) -> Principal:
    """Approval endpoints: accepts reviewer keys only."""
    principal = _registry(request).authenticate(presented)
    if principal is None:
        log.warning("auth.failed", ip=_client_ip(request), path=request.url.path)
        raise _unauthorized()
    if not principal.is_reviewer:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "A reviewer key is required.")
    return principal


# ───────────────────────── Rate limiting ─────────────────────────
class RateLimiter:
    """Fixed-window limiter (one-minute buckets), Redis-backed with in-memory fallback."""

    def __init__(self, limit_per_minute: int, redis_getter: Callable[[], Redis | None]) -> None:
        self.limit = limit_per_minute
        self._redis = redis_getter
        self._mem_window = -1
        self._mem: dict[str, int] = {}

    async def hit(self, key: str) -> int:
        """Count one request. Returns 0 if allowed, else the seconds until the window resets."""
        now = time.time()
        window = int(now // 60)
        retry_after = max(1, 60 - int(now) % 60)
        bucket = f"rl:{key}:{window}"

        redis = self._redis()
        if redis is not None:
            try:
                count = int(await redis.incr(bucket))
                await redis.expire(bucket, 90)
                return 0 if count <= self.limit else retry_after
            except Exception:
                log.warning("ratelimit.redis_failed_using_memory", exc_info=True)

        if window != self._mem_window:
            self._mem_window, self._mem = window, {}
        self._mem[bucket] = self._mem.get(bucket, 0) + 1
        return 0 if self._mem[bucket] <= self.limit else retry_after


async def _enforce_limit(request: Request, principal: Principal) -> None:
    limiter: RateLimiter = request.app.state.rate_limiter
    retry_after = await limiter.hit(principal.key_id)
    if retry_after:
        log.warning("ratelimit.exceeded", key_id=principal.key_id)
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded. Try again shortly.",
            headers={"Retry-After": str(retry_after)},
        )


async def authenticated_client(
    request: Request, principal: Principal = Depends(require_api_key)
) -> Principal:
    """Authenticate an employee-facing client, then apply its rate limit."""
    await _enforce_limit(request, principal)
    return principal


async def authenticated_reviewer(
    request: Request, principal: Principal = Depends(require_reviewer)
) -> Principal:
    """Authenticate a reviewer, then apply its rate limit."""
    await _enforce_limit(request, principal)
    return principal


__all__: list[Any] = [
    "API_KEY_HEADER",
    "KeyRegistry",
    "Principal",
    "RateLimiter",
    "authenticated_client",
    "authenticated_reviewer",
    "require_api_key",
    "require_reviewer",
]
