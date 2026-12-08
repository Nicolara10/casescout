"""Shared HTTP pipeline: allowlist -> cache -> budget -> send, with retries.

For one logical request:

1. The request is canonicalized and checked against the allowlist **before** the cache is read, so
   a warm cache can never serve a URL the transport would refuse.
2. Cache lookup (forced TTL). A hit consumes no budget. Identical in-flight requests in this
   process are coalesced behind one leader.
3. Up to ``max_attempts`` attempts (tenacity). Redirects are followed manually
   (``follow_redirects=False``): for **each hop** the allowlist is checked, then the budget is
   reserved, then the request is sent, so a refused hop spends nothing and an allowed redirect
   costs a request. After reserving, the cache is checked once more (another process may have
   filled it while we waited); if so the reservation is returned and no request is sent.
4. Responses are streamed with an uncompressed-byte limit. Only a 200 that parsed as the expected DTO
   (``parse``) is cached.

Retried: timeouts/connection errors, 502/503/504, and 429 when the server's wait fits our limits.
404 -> ``NotFound``; other 4xx are not retried. A query-priority call has one wait deadline shared
by coalescing, budget waits, backoff and Retry-After sleeps. A 429 persists a budget cooldown.

Logging records method, host, path, status and attempt counts only: never query strings, request
bodies, or credentials. Output handlers suppress ``httpx``/``httpcore`` records, which can
contain full URLs and headers.
"""

from __future__ import annotations

import email.utils
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar
from urllib.parse import parse_qs

import httpx
from pydantic import SecretStr
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from casescout.sources.allowlist import ALLOWLIST, AllowlistTransport, Target, canonical_target
from casescout.sources.budget import (
    CL_API,
    CL_LOOKUP,
    ApiBudget,
    Charge,
    Priority,
    WaitDeadline,
)
from casescout.sources.cache import HttpCache
from casescout.sources.errors import BudgetExhausted, DisallowedRequest, NotFound, SourceError

logger = logging.getLogger("casescout.sources.http")

T = TypeVar("T")

_TRANSIENT_STATUS = frozenset({502, 503, 504})
_REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
CL_HOST = "www.courtlistener.com"
_LOOKUP_PATH = "/api/rest/v4/citation-lookup/"
DEFAULT_MAX_BYTES = 1_000_000


class _DropWireLogs(logging.Filter):
    """Wire logs may contain URLs (including cursors) or headers at any level."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.partition(".")[0] not in {"httpx", "httpcore"}


_wire_log_filter = _DropWireLogs()


def configure_logging() -> None:
    """Protect existing output handlers; rerun after adding or replacing handlers."""
    handlers = set(logging.getLogger().handlers)
    for log in logging.root.manager.loggerDict.copy().values():
        if isinstance(log, logging.Logger) and log.name.partition(".")[0] in {"httpx", "httpcore"}:
            handlers.update(log.handlers)
    if logging.lastResort is not None:
        handlers.add(logging.lastResort)
    for handler in handlers:
        handler.addFilter(_wire_log_filter)


def _check_redirect(source: Target, dest: Target, where: str) -> None:
    """Step 3 may add a separate, narrow govinfo link-service policy here."""
    if (
        source.method != "GET"
        or dest.method != source.method
        or source.host != CL_HOST
        or dest.origin != source.origin
        or dest.params != source.params
        or not any(
            rule.host == source.host
            and rule.method == source.method
            and rule.path.fullmatch(source.path)
            and rule.path.fullmatch(dest.path)
            for rule in ALLOWLIST
        )
    ):
        raise DisallowedRequest(f"redirect outside the original operation refused: {where}")


def _cooldown_buckets(response: httpx.Response) -> tuple[str, ...]:
    try:
        body = response.json()
    except ValueError:
        body = response.text
    if isinstance(body, dict):
        if {"wait_until", "wait_util"} & body.keys() or any(
            isinstance(message, str) and "allowed rate" in message.lower()
            for message in body.values()
        ):
            return (CL_LOOKUP,)
        if isinstance(body.get("detail"), str):
            return (CL_API,)
    elif isinstance(body, str) and "allowed rate" in body.lower():
        return (CL_LOOKUP,)
    return (CL_API, CL_LOOKUP)


class _Transient(SourceError):
    """Retryable failure (timeout, connection error, 502/503/504)."""


class _RateLimited(BudgetExhausted):
    """Retryable 429 whose wait fits our limits. If attempts run out it surfaces as-is."""

    def __init__(self, message: str, wait_seconds: float, **kw: Any) -> None:
        super().__init__(message, retry_after=wait_seconds, **kw)
        self.wait_seconds = wait_seconds


@dataclass(frozen=True, slots=True)
class Credential:
    """A header value that may be attached only to requests whose origin matches exactly."""

    origin: str  # e.g. "https://www.courtlistener.com"
    header: str
    value: SecretStr

    def __repr__(self) -> str:
        return f"Credential(origin={self.origin!r}, header={self.header!r})"


@dataclass
class _Flight:
    event: threading.Event = field(default_factory=threading.Event)
    response: httpx.Response | None = None
    error: BaseException | None = None


def parse_wait_seconds(
    response: httpx.Response, now: float
) -> tuple[float | None, datetime | None]:
    """Seconds to wait after a 429 and the wait-until instant, from ``Retry-After`` or the body.

    ``Retry-After`` may be seconds or an HTTP date. The Citation Lookup body carries ``wait_until``
    (the docs misspell it ``wait_util``); both are read. Unparseable hints yield ``(None, None)``.
    """
    header = response.headers.get("retry-after")
    if header:
        try:
            seconds = float(header)
            if math.isfinite(seconds) and seconds >= 0:
                return seconds, datetime.fromtimestamp(now + seconds, UTC)
        except (OverflowError, OSError):
            pass
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(header)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                return max(0.0, when.timestamp() - now), when
            except (TypeError, ValueError):
                pass
    try:
        body = response.json()
    except ValueError:
        return None, None
    if isinstance(body, dict):
        raw = body.get("wait_until") or body.get("wait_util")
        if isinstance(raw, str):
            try:
                when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                return None, None
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            return max(0.0, when.timestamp() - now), when
    return None, None


class HttpGateway:
    def __init__(
        self,
        *,
        budget: ApiBudget,
        cache: HttpCache | None = None,
        priority: Priority | str = Priority.QUERY,
        transport: httpx.BaseTransport | None = None,
        max_attempts: int = 4,
        max_redirects: int = 5,
        backoff_initial: float = 1.0,
        backoff_max: float = 30.0,
        ingest_max_retry_after: float = 900.0,
        timeout: float = 30.0,
        user_agent: str = "casescout",
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(budget, ApiBudget):
            raise TypeError("an ApiBudget is required for any client that can reach the network")
        self.budget = budget
        self.cache = cache
        self._priority = Priority(priority)
        self._max_attempts = max_attempts
        self._max_redirects = max_redirects
        self._ingest_max_retry_after = ingest_max_retry_after
        self._clock = clock
        self._sleep = sleep
        self._backoff = wait_exponential_jitter(initial=backoff_initial, max=backoff_max)
        self._lock = threading.Lock()
        self._flights: dict[str, _Flight] = {}
        self._client = httpx.Client(
            transport=AllowlistTransport(transport),
            follow_redirects=False,
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={"User-Agent": user_agent, "Accept-Encoding": "identity"},
            event_hooks={"response": [self._prepare_redirect]},
        )

    @property
    def priority(self) -> Priority:
        """Fixed at construction by the composition root."""
        return self._priority

    def close(self) -> None:
        self._client.close()

    # -- public entry point ----------------------------------------------------------------

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
        credential: Credential | None = None,
        ttl: timedelta | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        parse: Callable[[httpx.Response], T],
        cacheable: Callable[[T], bool] | None = None,
    ) -> T:
        """Fetch ``url`` and return ``parse(response)``.

        ``parse`` must raise ``SourceError`` for a malformed or mismatched body; such a response is
        never cached. The budget charge is derived from the request itself, not from the caller.
        """
        deadline = self.budget.new_deadline() if self._priority is Priority.QUERY else None
        request = self._client.build_request(method, url, params=params, data=data)
        # ``key_for`` validates (allowlist + path canonicalization) before the cache is read; with
        # no cache, ``_attempt`` validates every hop before budget and I/O.
        key = HttpCache.key_for(request) if (self.cache is not None and ttl) else None

        if key is None:
            return self._leader(request, None, None, credential, max_bytes, parse, None, deadline)

        hit = self._cache_get(key, request, max_bytes, parse, cacheable)
        if hit is not None:
            return hit[1]
        with self._lock:
            flight = self._flights.get(key)
            leader = flight is None
            if flight is None:
                flight = self._flights[key] = _Flight()
        if not leader:
            if not flight.event.wait(deadline.remaining if deadline is not None else None):
                raise BudgetExhausted(
                    "wait deadline exceeded coalescing request", window="deadline"
                )
            if flight.error is not None:
                raise flight.error
            assert flight.response is not None
            self._check_size(len(flight.response.content), max_bytes, request.url.path)
            return parse(flight.response)
        try:
            return self._leader(
                request, key, ttl, credential, max_bytes, parse, cacheable, deadline, flight
            )
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._flights.pop(key, None)
            flight.event.set()

    # -- internals -------------------------------------------------------------------------

    def _cache_get(
        self,
        key: str,
        request: httpx.Request,
        max_bytes: int,
        parse: Callable[[httpx.Response], T],
        cacheable: Callable[[T], bool] | None,
    ) -> tuple[httpx.Response, T] | None:
        assert self.cache is not None
        hit = self.cache.get(key)
        if hit is None:
            return None
        try:
            self._check_size(len(hit.body), max_bytes, request.url.path)
            if hit.final_path is not None:
                final = httpx.Request(request.method, request.url.copy_with(path=hit.final_path))
                _check_redirect(canonical_target(request), canonical_target(final), "cached path")
                request = final
            headers = {"content-type": hit.content_type} if hit.content_type else {}
            response = httpx.Response(
                hit.status, content=hit.body, headers=headers, request=request
            )
            value = parse(response)
            if cacheable is None or cacheable(value):
                return response, value
        except (SourceError, httpx.InvalidURL):
            pass
        self.cache.delete(key)  # stale/invalid entry: treat as a miss
        return None

    def _leader(
        self,
        request: httpx.Request,
        key: str | None,
        ttl: timedelta | None,
        credential: Credential | None,
        max_bytes: int,
        parse: Callable[[httpx.Response], T],
        cacheable: Callable[[T], bool] | None,
        deadline: WaitDeadline | None,
        flight: _Flight | None = None,
    ) -> T:
        recheck = (
            (lambda: self._cache_get(key, request, max_bytes, parse, cacheable))
            if key is not None
            else None
        )
        result = self._send_with_retries(request, credential, max_bytes, recheck, deadline)
        if isinstance(result, tuple):
            response, value = result
            if flight is not None:
                flight.response = response
            return value
        response = result
        value = parse(response)
        if flight is not None:
            flight.response = response
        if (
            key is not None
            and ttl is not None
            and self.cache is not None
            and (cacheable is None or cacheable(value))
        ):
            final_path = response.request.url.path
            self.cache.put(
                key,
                response,
                ttl,
                final_path=final_path if final_path != request.url.path else None,
            )
        return value

    def _wait(self, state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, _RateLimited):
            return exc.wait_seconds
        return self._backoff(state)

    def _send_with_retries(
        self,
        request: httpx.Request,
        credential: Credential | None,
        max_bytes: int,
        recheck: Callable[[], tuple[httpx.Response, T] | None] | None,
        deadline: WaitDeadline | None,
    ) -> httpx.Response | tuple[httpx.Response, T]:
        retrying = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._wait,
            retry=retry_if_exception_type((_Transient, _RateLimited)),
            sleep=deadline.sleep if deadline is not None else self._sleep,
            reraise=True,
        )
        return retrying(self._attempt, request, credential, max_bytes, recheck, deadline)

    @staticmethod
    def _charges(request: httpx.Request, target: Target) -> list[Charge]:
        """Derive what a request costs from the request itself (never caller-selected)."""
        if target.host != CL_HOST:
            return []  # govinfo has no CourtListener budget; Step 3 adds its own bucket
        charges = [Charge(CL_API, 1)]
        if target.method == "POST" and target.path == _LOOKUP_PATH:
            form = parse_qs(request.content.decode("utf-8", errors="replace"))
            lines = [ln for ln in form.get("text", [""])[0].splitlines() if ln.strip()]
            charges.append(Charge(CL_LOOKUP, max(1, len(lines))))
        return charges

    def _attempt(
        self,
        request: httpx.Request,
        credential: Credential | None,
        max_bytes: int,
        recheck: Callable[[], tuple[httpx.Response, T] | None] | None,
        deadline: WaitDeadline | None,
    ) -> httpx.Response | tuple[httpx.Response, T]:
        current = request
        for hop in range(self._max_redirects + 1):
            target = canonical_target(current)  # every hop, before budget and I/O
            if credential is not None and target.origin == credential.origin:
                current.headers[credential.header] = credential.value.get_secret_value()
            where = f"{target.method} {target.host}{target.path}"
            charges = self._charges(current, target)
            reservation = self.budget.acquire(charges, self._priority, deadline) if charges else ()
            if hop == 0 and recheck is not None:
                cached = recheck()
                if cached is not None:  # filled while we waited: give the budget back
                    self.budget.release(reservation)
                    return cached
            try:
                raw = self._client.send(current, stream=True)
                try:
                    logger.debug("response %s: %s", raw.status_code, where)
                    self._check_encoding(raw, where)
                    if raw.status_code in _REDIRECT_STATUS:
                        current = raw.extensions["casescout.redirect"]
                        continue
                    response = self._read_bounded(raw, max_bytes, where)
                finally:
                    raw.close()
            except httpx.TooManyRedirects as exc:  # pragma: no cover - redirects are manual
                raise SourceError(f"too many redirects: {where}") from exc
            except httpx.TransportError as exc:
                logger.warning("transport error (%s): %s", type(exc).__name__, where)
                raise _Transient(f"transport error {type(exc).__name__}: {where}") from exc

            return self._check_status(response, where, charges, deadline)
        raise SourceError(f"too many redirects: {where}")

    @staticmethod
    def _check_encoding(raw: httpx.Response, where: str) -> None:
        encodings = raw.headers.get_list("content-encoding", split_commas=True)
        if any(encoding.strip().lower() != "identity" for encoding in encodings):
            raise SourceError(f"unsupported Content-Encoding: {where}")

    @staticmethod
    def _check_size(size: int, max_bytes: int, where: str) -> None:
        if size > max_bytes:
            raise SourceError(f"response exceeds the {max_bytes}-byte limit: {where}")

    @staticmethod
    def _read_bounded(raw: httpx.Response, max_bytes: int, where: str) -> httpx.Response:
        body = bytearray()
        # Mock transports can return an already-buffered response; real responses use iter_raw.
        for chunk in (raw.content,) if raw.is_stream_consumed else raw.iter_raw():
            HttpGateway._check_size(len(body) + len(chunk), max_bytes, where)
            body.extend(chunk)
        keep = {k: raw.headers[k] for k in ("content-type", "retry-after") if k in raw.headers}
        return httpx.Response(
            raw.status_code, headers=keep, content=bytes(body), request=raw.request
        )

    def _prepare_redirect(self, response: httpx.Response) -> None:
        # The response hook runs before httpx examines Location, even with redirects disabled.
        if response.status_code not in _REDIRECT_STATUS:
            return
        prev = response.request
        source = canonical_target(prev)
        where = f"{source.method} {source.host}{source.path}"
        location = response.headers.get("location")
        if not location or source.method != "GET":
            raise DisallowedRequest(f"redirect refused: {where}")
        try:
            url = prev.url.join(location)
            if not url.query and prev.url.query:
                url = url.copy_with(query=prev.url.query)
            # Do not forward headers or bodies. Credentials are reattached by origin at send.
            redirect = self._client.build_request("GET", url)
            dest = canonical_target(redirect)
        except (DisallowedRequest, httpx.InvalidURL, ValueError):
            raise DisallowedRequest(f"invalid redirect URL refused: {where}") from None
        _check_redirect(source, dest, where)
        response.extensions["casescout.redirect"] = redirect

    def _check_status(
        self,
        response: httpx.Response,
        where: str,
        charges: list[Charge],
        deadline: WaitDeadline | None,
    ) -> httpx.Response:
        status = response.status_code
        if 200 <= status < 300:
            return response
        if status == 404:
            raise NotFound(f"not found: {where}", status_code=404)
        if status in _TRANSIENT_STATUS:
            raise _Transient(f"HTTP {status}: {where}", status_code=status)
        if status == 429:
            self._raise_for_429(response, where, charges, deadline)
        if status in (401, 403):
            raise SourceError(
                f"HTTP {status} (authentication failed; check the API token): {where}",
                status_code=status,
            )
        raise SourceError(f"HTTP {status}: {where}", status_code=status)

    def _raise_for_429(
        self,
        response: httpx.Response,
        where: str,
        charges: list[Charge],
        deadline: WaitDeadline | None,
    ) -> None:
        now = self._clock()
        seconds, until = parse_wait_seconds(response, now)
        if seconds is None:
            # Persist a short fallback cooldown without inventing a server-supplied `until`.
            seconds = 5.0
        if charges:  # only CourtListener has budget charges in Step 2
            for bucket in _cooldown_buckets(response):
                self.budget.set_cooldown(bucket, now + seconds)
        limit = deadline.remaining if deadline is not None else self._ingest_max_retry_after
        if seconds > limit:
            raise BudgetExhausted(
                f"HTTP 429, server asks to wait {seconds:.0f}s: {where}",
                retry_after=seconds,
                wait_until=until,
                window="server",
                status_code=429,
            )
        raise _RateLimited(
            f"HTTP 429: {where}", seconds, wait_until=until, window="server", status_code=429
        )
