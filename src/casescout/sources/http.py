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
A 503 (or 429) with ``Retry-After`` sleeps that long instead of the exponential backoff.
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
import re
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

from casescout.sources.allowlist import (
    ALLOWLIST,
    GOVINFO_API_HOST,
    GOVINFO_CONTENT_PATH,
    GOVINFO_LINK_PATH,
    GOVINFO_WWW_HOST,
    AllowlistTransport,
    Target,
    canonical_target,
)
from casescout.sources.budget import (
    CL_API,
    CL_LOOKUP,
    GOVINFO_API,
    GOVINFO_WWW,
    ApiBudget,
    Charge,
    Priority,
    WaitDeadline,
)
from casescout.sources.cache import HttpCache
from casescout.sources.errors import (
    BudgetExhausted,
    DisallowedRequest,
    EgressDisabled,
    NotFound,
    SourceError,
)

logger = logging.getLogger("casescout.sources.http")

T = TypeVar("T")

_TRANSIENT_STATUS = frozenset({502, 503, 504})
_REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
CL_HOST = "www.courtlistener.com"
_LOOKUP_PATH = "/api/rest/v4/citation-lookup/"
DEFAULT_MAX_BYTES = 1_000_000
_COOLDOWN_STATUS = frozenset({429, 503})
_ERROR_BODY_LIMIT = 65_536  # a 429/503 body is only a hint; never let it block the cooldown
# Header values we will send: printable ASCII, no leading/trailing space, no control characters.
_HEADER_VALUE = re.compile(r"[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?")
_JSON_ROUTE = ("POST", GOVINFO_API_HOST, "/search")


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


def _check_govinfo_redirect(source: Target, dest: Target) -> bool:
    """The only govinfo redirect: link service -> HTML content for the *same title*, no query."""
    link = GOVINFO_LINK_PATH.fullmatch(source.path)
    content = GOVINFO_CONTENT_PATH.fullmatch(dest.path)
    return (
        source.host == GOVINFO_WWW_HOST
        and source.method == dest.method == "GET"
        and dest.origin == source.origin
        and dest.params == ()
        and link is not None
        and content is not None
        and link["title"] == content["title"]
    )


def _redirect_url(prev: httpx.URL, location: str) -> httpx.URL:
    """Resolve ``location``; CourtListener redirects keep the query (a merged cluster 301)."""
    url = prev.join(location)
    if prev.host == CL_HOST and not url.query and prev.query:
        url = url.copy_with(query=prev.query)
    return url


def _check_redirect(source: Target, dest: Target, where: str) -> None:
    if _check_govinfo_redirect(source, dest):
        return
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
    except (ValueError, RecursionError):  # RecursionError: a pathologically nested hint body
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
    """Retryable failure (timeout, connection error, 502/503/504).

    ``wait_seconds`` is the server's ``Retry-After`` for a 503 when it fits our limits.
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, wait_seconds: float | None = None
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.wait_seconds = wait_seconds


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


def _kept_headers(raw: httpx.Response, names: tuple[str, ...]) -> list[tuple[bytes, bytes]]:
    """The named headers as the *original wire bytes*.

    A synthetic response must never be built from decoded ``str`` values: httpx re-encodes those
    as ASCII, so a non-ASCII value it happily accepted on receipt would raise
    ``UnicodeEncodeError`` here, ahead of the status handling (and the 429 cooldown) that follows.
    """
    wanted = {name.encode("ascii") for name in names}
    return [(k, v) for k, v in raw.headers.raw if k.lower() in wanted]


def parse_retry_after(header: str | None, now: float) -> tuple[float, datetime] | None:
    """Seconds and instant from a ``Retry-After`` value (delta-seconds or HTTP date), else ``None``.

    Works on the decoded header string only; nothing is re-encoded, so a malformed or non-ASCII
    wire value is simply unusable (``None``) and can never raise.
    """
    if not header or not header.isascii():
        return None
    try:
        seconds = float(header)
        if math.isfinite(seconds) and seconds >= 0:
            return seconds, datetime.fromtimestamp(now + seconds, UTC)
    except (OverflowError, OSError):
        return None
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(header)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            return max(0.0, when.timestamp() - now), when
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    return None


def parse_wait_seconds(
    response: httpx.Response, now: float
) -> tuple[float | None, datetime | None]:
    """Seconds to wait after a 429 and the wait-until instant, from ``Retry-After`` or the body.

    ``Retry-After`` may be seconds or an HTTP date. The Citation Lookup body carries ``wait_until``
    (the docs misspell it ``wait_util``); both are read. Unparseable hints yield ``(None, None)``.
    """
    parsed = parse_retry_after(response.headers.get("retry-after"), now)
    if parsed is not None:
        return parsed
    try:
        body = response.json()
    except (ValueError, RecursionError):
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


class DenyAllTransport(httpx.BaseTransport):
    """Belt and braces for a cache-only gateway: the transport under it cannot send either, so a
    code path that somehow bypassed the gateway's own check still reaches no network."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise EgressDisabled(
            f"outbound requests are disabled (local-only sources): {request.method} {request.url.host}"
        )


class HttpGateway:
    """``network_enabled=False`` makes a CACHE-ONLY gateway (local-only sources, ARCHITECTURE §1 H7
    claim S): the allowlist and the cache work exactly as usual, but a request the cache cannot
    answer raises ``EgressDisabled`` BEFORE any credential, budget or I/O, and the transport is
    deny-all (any ``transport=`` argument is ignored). Query-time clients are built this way when
    ``Settings.local_only_sources`` is on; the operator-driven ingest clients never are."""

    def __init__(
        self,
        *,
        budget: ApiBudget,
        cache: HttpCache | None = None,
        priority: Priority | str = Priority.QUERY,
        transport: httpx.BaseTransport | None = None,
        network_enabled: bool = True,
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
        self._network_enabled = network_enabled
        self._client = httpx.Client(
            transport=AllowlistTransport(transport if network_enabled else DenyAllTransport()),
            follow_redirects=False,
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={"User-Agent": user_agent, "Accept-Encoding": "identity"},
            event_hooks={"response": [self._prepare_redirect]},
        )

    @property
    def priority(self) -> Priority:
        """Fixed at construction by the composition root."""
        return self._priority

    @property
    def network_enabled(self) -> bool:
        return self._network_enabled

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
        json: Any = None,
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
        if json is not None:
            if data is not None:
                raise ValueError("give either data or json, not both")
            parts = httpx.URL(url)
            if (method.upper(), parts.host, parts.path) != _JSON_ROUTE:
                # Charges are derived per accepted payload format; only govinfo /search takes JSON.
                raise DisallowedRequest(f"JSON bodies are not accepted for {method} {parts.host}")
        deadline = self.budget.new_deadline() if self._priority is Priority.QUERY else None
        request = self._client.build_request(method, url, params=params, data=data, json=json)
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
                url = request.url.copy_with(path=hit.final_path)
                if request.url.host != CL_HOST:  # only CourtListener redirects keep the query
                    url = url.copy_with(query=None)
                final = httpx.Request(request.method, url)
                _check_redirect(canonical_target(request), canonical_target(final), "cached path")
                request = final
            headers = []
            if hit.content_type:
                headers.append((b"content-type", hit.content_type.encode("utf-8")))
            if hit.last_modified:
                headers.append((b"last-modified", hit.last_modified.encode("utf-8")))
            # when the body was fetched
            headers.append((b"x-casescout-cached-at", str(hit.stored_at).encode("ascii")))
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
        if isinstance(exc, (_RateLimited, _Transient)) and exc.wait_seconds is not None:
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
        if target.host == GOVINFO_API_HOST:
            return [Charge(GOVINFO_API, 1)]
        if target.host == GOVINFO_WWW_HOST:
            return [Charge(GOVINFO_WWW, 1)]
        if target.host != CL_HOST:
            return []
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
            if not self._network_enabled:  # cache-only: nothing below this line may ever run
                raise EgressDisabled(
                    f"outbound requests are disabled (local-only sources): "
                    f"{target.method} {target.host}{target.path}"
                )
            if credential is not None and target.origin == credential.origin:
                value = credential.value.get_secret_value()
                if not _HEADER_VALUE.fullmatch(value):  # never reaches the wire, never echoed
                    raise SourceError("credential value is malformed")
                current.headers[credential.header] = value
            where = f"{target.method} {target.host}{target.path}"
            charges = self._charges(current, target)
            reservation = self.budget.acquire(charges, self._priority, deadline) if charges else ()
            if hop == 0 and recheck is not None:
                cached = recheck()
                if cached is not None:  # filled while we waited: give the budget back
                    self.budget.release(reservation)
                    return cached
            failure: str | None = None
            try:
                raw = self._client.send(current, stream=True)
                try:
                    logger.debug("response %s: %s", raw.status_code, where)
                    status = raw.status_code
                    if 200 <= status < 300:
                        self._check_encoding(raw, where)
                        response = self._read_bounded(raw, max_bytes, where)
                    elif status in _REDIRECT_STATUS:
                        self._check_encoding(raw, where)
                        current = raw.extensions["casescout.redirect"]
                        continue
                    else:
                        # Classify from status and headers alone. The body is never needed to
                        # decide (a 400 is "not found", a 429/503 is a cooldown) and a hostile or
                        # undecodable one must not change that, so it is only a best-effort hint.
                        response = self._read_hint(
                            raw, wanted=status == 429 and self._needs_body_hint(raw, charges)
                        )
                finally:
                    raw.close()
            except httpx.TooManyRedirects as exc:  # pragma: no cover - redirects are manual
                raise SourceError(f"too many redirects: {where}") from exc
            except httpx.TransportError as exc:
                # Only the type survives: a protocol error can quote the request headers, and a
                # chained cause would carry a credential into tracebacks and logs.
                failure = type(exc).__name__
            if failure is not None:
                logger.warning("transport error (%s): %s", failure, where)
                raise _Transient(f"transport error {failure}: {where}")

            try:
                return self._check_status(response, where, charges, deadline)
            except SourceError as exc:
                exc.hop_host, exc.hop_path = target.host, target.path
                raise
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

    def _needs_body_hint(self, raw: httpx.Response, charges: list[Charge]) -> bool:
        """Whether a 429's body must be consulted to act on it.

        CourtListener's body says *which* of its two buckets to cool down, so it is read (best
        effort). For govinfo the charged bucket is known from the hop, so a usable ``Retry-After``
        header is enough and the body is never iterated (a slow stream must not delay the shared
        cooldown). Without a usable header the body may still carry a wait hint.
        """
        if any(c.bucket in (CL_API, CL_LOOKUP) for c in charges):
            return True
        return parse_retry_after(raw.headers.get("retry-after"), self._clock()) is None

    @staticmethod
    def _read_hint(raw: httpx.Response, *, wanted: bool) -> httpx.Response:
        """An error response reduced to status, ``Retry-After`` and an optional small body.

        Never raises: a body that fails to read (reset, timeout, bad encoding), is compressed or
        is oversized is simply absent. Only a 429 body (CourtListener's throttle hint) is wanted.
        """
        body = bytearray()
        encodings = raw.headers.get_list("content-encoding", split_commas=True)
        if wanted and all(e.strip().lower() == "identity" for e in encodings):
            try:
                for chunk in (raw.content,) if raw.is_stream_consumed else raw.iter_raw():
                    body.extend(chunk)
                    if len(body) > _ERROR_BODY_LIMIT:
                        body.clear()
                        break
            except (httpx.HTTPError, httpx.StreamError, OSError):
                body.clear()
        return httpx.Response(
            raw.status_code,
            headers=_kept_headers(raw, ("content-type", "retry-after")),
            content=bytes(body),
            request=raw.request,
        )

    @staticmethod
    def _read_bounded(raw: httpx.Response, max_bytes: int, where: str) -> httpx.Response:
        body = bytearray()
        # Mock transports can return an already-buffered response; real responses use iter_raw.
        for chunk in (raw.content,) if raw.is_stream_consumed else raw.iter_raw():
            HttpGateway._check_size(len(body) + len(chunk), max_bytes, where)
            body.extend(chunk)
        return httpx.Response(
            raw.status_code,
            headers=_kept_headers(raw, ("content-type", "retry-after", "last-modified")),
            content=bytes(body),
            request=raw.request,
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
            url = _redirect_url(prev.url, location)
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
            wait = (
                self._retry_after(response, status, where, charges, deadline)
                if status == 503
                else None
            )
            raise _Transient(f"HTTP {status}: {where}", status_code=status, wait_seconds=wait)
        if status == 429:
            self._raise_for_429(response, where, charges, deadline)
        if status in (401, 403):
            raise SourceError(
                f"HTTP {status} (authentication failed; check the API token): {where}",
                status_code=status,
            )
        raise SourceError(f"HTTP {status}: {where}", status_code=status)

    def _retry_after(
        self,
        response: httpx.Response,
        status: int,
        where: str,
        charges: list[Charge],
        deadline: WaitDeadline | None,
    ) -> float | None:
        """Seconds a 503 asks us to wait (``Retry-After`` only); too long a wait is a stop."""
        now = self._clock()
        seconds, until = parse_wait_seconds(response, now)
        if seconds is None or "retry-after" not in response.headers:
            return None
        for charge in charges:  # every process sharing the budget file waits too
            self.budget.set_cooldown(charge.bucket, now + seconds)
        limit = deadline.remaining if deadline is not None else self._ingest_max_retry_after
        if seconds > limit:
            raise BudgetExhausted(
                f"HTTP {status}, server asks to wait {seconds:.0f}s: {where}",
                retry_after=seconds,
                wait_until=until,
                window="server",
                status_code=status,
            )
        return seconds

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
            # govinfo (api.data.gov) limits are hourly, so a longer pause is the polite default.
            seconds = 5.0 if any(c.bucket in (CL_API, CL_LOOKUP) for c in charges) else 60.0
        if charges:
            if any(c.bucket in (CL_API, CL_LOOKUP) for c in charges):
                buckets = _cooldown_buckets(response)
            else:
                buckets = tuple(c.bucket for c in charges)
            for bucket in buckets:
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
