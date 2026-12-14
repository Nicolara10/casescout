"""Build a ``CourtListenerClient`` or ``GovinfoClient`` from settings-shaped values.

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
from casescout.sources.govinfo import GovinfoClient


class CourtListenerSettings(Protocol):
    courtlistener_api_token: SecretStr | None
    data_dir: Path
    cl_per_minute: int
    cl_per_hour: int
    cl_per_day: int
    cl_query_reserve: int
    cl_lookup_per_minute: int
    cl_query_max_wait: float
    govinfo_per_hour: int
    govinfo_www_per_minute: int
    http_cache_max_bytes: int
    http_max_response_bytes: int
    http_max_opinion_bytes: int

    @property
    def http_cache_file(self) -> Path: ...

    @property
    def api_budget_file(self) -> Path: ...


class GovinfoSettings(Protocol):
    govinfo_api_key: SecretStr | None
    data_dir: Path
    govinfo_per_hour: int
    govinfo_www_per_minute: int
    cl_query_max_wait: float
    http_cache_max_bytes: int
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
        govinfo_per_hour=settings.govinfo_per_hour,
        govinfo_www_per_minute=settings.govinfo_www_per_minute,
    )


def build_courtlistener_client(
    settings: CourtListenerSettings,
    *,
    priority: Priority | str,
    transport: httpx.BaseTransport | None = None,
    network_enabled: bool = True,
) -> CourtListenerClient:
    """``network_enabled=False`` builds the CACHE-ONLY client used at QUERY time in local-only
    mode (see ``HttpGateway``). The ingest CLIs never pass it: ingest is the one place that talks
    to the sources, driven by the operator's seeds rather than by a matter."""
    priority = Priority(priority)
    secure_dir(settings.data_dir, tighten_existing=True)  # the app's own data dir: 0700
    return CourtListenerClient.create(
        network_enabled=network_enabled,
        token=settings.courtlistener_api_token,
        cache=HttpCache(settings.http_cache_file, max_bytes=settings.http_cache_max_bytes),
        budget=ApiBudget(settings.api_budget_file, budget_limits_from(settings)),
        priority=priority,
        transport=transport,
        max_response_bytes=settings.http_max_response_bytes,
        max_opinion_bytes=settings.http_max_opinion_bytes,
    )


def build_govinfo_client(
    settings: GovinfoSettings,
    *,
    priority: Priority | str,
    transport: httpx.BaseTransport | None = None,
    network_enabled: bool = True,
) -> GovinfoClient:
    """The budget file is shared with the CourtListener client; only the govinfo buckets differ.
    ``network_enabled=False``: the cache-only query-time client (see ``build_courtlistener_client``).
    """
    priority = Priority(priority)
    secure_dir(settings.data_dir, tighten_existing=True)
    limits = BudgetLimits(
        govinfo_per_hour=settings.govinfo_per_hour,
        govinfo_www_per_minute=settings.govinfo_www_per_minute,
        query_max_wait=settings.cl_query_max_wait,
    )
    return GovinfoClient.create(
        network_enabled=network_enabled,
        api_key=settings.govinfo_api_key,
        cache=HttpCache(settings.http_cache_file, max_bytes=settings.http_cache_max_bytes),
        budget=ApiBudget(settings.api_budget_file, limits),
        priority=priority,
        transport=transport,
        max_response_bytes=settings.http_max_opinion_bytes,
    )
