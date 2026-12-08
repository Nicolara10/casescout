"""Build a ``CourtListenerClient`` from settings-shaped values.

``sources`` must not import ``casescout.config`` (§3), so composition roots pass their ``Settings``
object; it is accepted structurally via ``CourtListenerSettings``. The priority is fixed here, once,
by the composition root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import httpx
from pydantic import SecretStr

from casescout.sources.budget import ApiBudget, BudgetLimits, Priority
from casescout.sources.cache import HttpCache
from casescout.sources.courtlistener import CourtListenerClient
from casescout.sources.fsutil import secure_dir


class CourtListenerSettings(Protocol):
    courtlistener_api_token: SecretStr | None
    data_dir: Path
    cl_per_minute: int
    cl_per_hour: int
    cl_per_day: int
    cl_query_reserve: int
    cl_lookup_per_minute: int
    cl_query_max_wait: float
    http_cache_max_bytes: int
    http_max_response_bytes: int
    http_max_opinion_bytes: int

    @property
    def http_cache_file(self) -> Path: ...

    @property
    def api_budget_file(self) -> Path: ...


def budget_limits_from(settings: CourtListenerSettings) -> BudgetLimits:
    return BudgetLimits(
        per_minute=settings.cl_per_minute,
        per_hour=settings.cl_per_hour,
        per_day=settings.cl_per_day,
        query_reserve=settings.cl_query_reserve,
        lookup_per_minute=settings.cl_lookup_per_minute,
        query_max_wait=settings.cl_query_max_wait,
    )


def build_courtlistener_client(
    settings: CourtListenerSettings,
    *,
    priority: Priority | str,
    transport: httpx.BaseTransport | None = None,
) -> CourtListenerClient:
    priority = Priority(priority)
    secure_dir(settings.data_dir, tighten_existing=True)  # the app's own data dir: 0700
    return CourtListenerClient.create(
        token=settings.courtlistener_api_token,
        cache=HttpCache(settings.http_cache_file, max_bytes=settings.http_cache_max_bytes),
        budget=ApiBudget(settings.api_budget_file, budget_limits_from(settings)),
        priority=priority,
        transport=transport,
        max_response_bytes=settings.http_max_response_bytes,
        max_opinion_bytes=settings.http_max_opinion_bytes,
    )
