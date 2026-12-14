"""``create_app(settings)``: the FastAPI composition root (ARCHITECTURE §3, §10.2, §13).

Startup split
-------------
* **Long-lived, built once at startup** (lifespan; nothing heavy happens at import): the LLM
  provider, source clients, embedder, vector store, citation graph, ``ApiBudget`` and the
  ``ResearchAgent`` that wires them (all via ``casescout.composition``, which is also the only
  place the H7 remote gate is read).
* **Per thread**: the SQLite connection. ``MetadataStore`` keeps one connection per thread, so
  the sync agent can run in the worker pool, and use its own classifier pool, with one shared
  store object and no connection ever crossing threads.
* **Per request**: a ``request_id`` and one ``agent.run`` in the threadpool.

``create_app`` accepts ``deps`` so tests (and Step 16/17) can inject a fake agent.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from typing import Any, Protocol

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from casescout.agent import ResearchRequest
from casescout.api.errors import (
    BODY_TOO_LARGE,
    INTERNAL,
    INVALID_REQUEST,
    TOO_MANY_REQUESTS,
    ApiProblem,
    ProblemSpec,
    problem_for,
    problem_response,
)
from casescout.api.logs import (
    configure_api_logging,
    describe_label,
    describe_text,
    request_id_var,
)
from casescout.api.middleware import BodyTooLarge, HardeningMiddleware
from casescout.api.models import MAX_BODY_BYTES, ResearchBody
from casescout.api.static import load_assets
from casescout.composition import build_compare_engine, build_research_agent
from casescout.config import Settings, check_local_only
from casescout.domain import (
    REQUEST_ID_PATTERN,
    CompareResult,
    ResearchResponse,
    check_report_shape,
)
from casescout.sources.budget import (
    CL_API,
    CL_LOOKUP,
    GOVINFO_API,
    GOVINFO_WWW,
    ApiBudget,
    Priority,
)
from casescout.sources.factory import budget_limits_from

log = logging.getLogger(__name__)

BUDGET_BUCKETS = {
    "courtlistener": CL_API,
    "citation_lookup": CL_LOOKUP,
    "govinfo_api": GOVINFO_API,
    "govinfo_www": GOVINFO_WWW,
}
# The agent's own 120 s wall-clock budget bounds a run; the threadpool keeps the loop free.

# FastAPI's built-in OpenTelemetry can record exception messages, stack traces and the raw request
# body and export them to any configured OTLP endpoint. That would bypass the "no user text, no
# secrets" rule, so every signal is off and FASTAPI_OTEL_AUTO_CONFIGURE is ignored.
TELEMETRY_OFF = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}

# DNS-rebinding guard: a browser tricked into resolving an attacker's name to 127.0.0.1 sends that
# name in ``Host``. SECURITY (REQUIRED before ANY non-loopback exposure): there is no
# authentication yet. ``python -m casescout.serve`` binds 127.0.0.1 by default and refuses anything
# else until real auth exists; these two guards (Host check, concurrency cap) are local-use
# mitigations only. See docs/PRE_LIVE_CHECKLIST.md.
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]
RETRY_AFTER_BUSY = "10"


class Researcher(Protocol):
    def run(self, request: ResearchRequest) -> ResearchResponse: ...


class Comparer(Protocol):
    def run(self, request: ResearchRequest) -> CompareResult: ...


class CorpusInfo(Protocol):
    def count_cases(self) -> int: ...
    def corpus_as_of(self) -> datetime | None: ...


class BudgetInfo(Protocol):
    def remaining(self, bucket: str, priority: Priority | str) -> dict[str, int]: ...


@dataclass
class ApiDeps:
    """What the endpoints need. ``close`` releases whatever the creator owns at shutdown."""

    agent: Researcher
    corpus: CorpusInfo
    budget: BudgetInfo
    close: Callable[[], None] | None = None
    # Only built (and only used) when ``Settings.enable_compare`` is set.
    comparer: Comparer | None = None


def build_deps(settings: Settings) -> ApiDeps:
    """The real long-lived collaborators (embedder, vectors, graph, clients, agent), built once."""

    def request_scoped_id() -> str:
        # One id per request: the middleware's, which the worker thread inherits via contextvars.
        current = request_id_var.get()
        return current if re.fullmatch(REQUEST_ID_PATTERN, current) else "req_" + uuid.uuid4().hex

    runtime = build_research_agent(settings, id_factory=request_scoped_id)
    return ApiDeps(
        agent=runtime.agent,
        corpus=runtime.store,
        budget=ApiBudget(settings.api_budget_file, budget_limits_from(settings)),
        close=runtime.close,
        comparer=build_compare_engine(settings, runtime) if settings.enable_compare else None,
    )


def create_app(settings: Settings, *, deps: ApiDeps | None = None) -> FastAPI:
    check_local_only(settings)  # refuse to start on a contradictory source configuration
    configure_api_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "deps", None) is None:
            app.state.deps = await run_in_threadpool(build_deps, settings)
        try:
            yield
        finally:
            close = app.state.deps.close
            if close is not None:
                await run_in_threadpool(close)

    # No /docs, /redoc or /openapi.json: they load third-party scripts and widen the surface.
    app = FastAPI(
        title="CaseScout",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        telemetry=TELEMETRY_OFF,  # type: ignore[arg-type]
        # No trailing-slash redirects: Starlette would answer `/research/?q=...` with a 307 whose
        # `Location` reflects the request's query string (audit web-H1). A wrong path is a 404.
        redirect_slashes=False,
    )
    app.state.deps = deps
    # Added first = inner: a rejected Host still gets the security headers from the outer one.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    app.add_middleware(HardeningMiddleware, max_body_bytes=MAX_BODY_BYTES)
    # Each /research holds a worker thread for up to ~120 s: cap them, refuse the rest at once. A
    # /compare slot can be held longer: ~120 s (agent) plus one baseline LLM call (its timeout).
    research_slots = asyncio.Semaphore(settings.api_max_concurrent_research)

    def get_deps(request: Request) -> ApiDeps:
        found: ApiDeps | None = request.app.state.deps
        if found is None:  # lifespan has not run (misuse): fail closed, say nothing
            raise ApiProblem(INTERNAL)
        return found

    # -- error rendering (never echoes input, messages or tracebacks) -------------------------

    @app.exception_handler(ApiProblem)
    async def _problem(_: Request, exc: ApiProblem) -> Any:
        return problem_response(
            exc.spec, request_id_var.get(), headers=exc.headers, fields=exc.fields
        )

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> Any:
        # Field NAMES only: pydantic's ``input``/``msg`` can quote the user's text.
        names = sorted(
            {
                (
                    str(e["loc"][1])
                    if len(e["loc"]) > 1 and e["loc"][1] in ("situation", "side", "forum")
                    else "body"
                )
                for e in exc.errors()
            }
        )
        log.info("request_invalid", extra={"fields": {"fields": names}})
        return problem_response(INVALID_REQUEST, request_id_var.get(), fields=names)

    @app.exception_handler(BodyTooLarge)
    async def _too_large(_: Request, __: BodyTooLarge) -> Any:
        return problem_response(BODY_TOO_LARGE, request_id_var.get())

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> Any:
        # FastAPI re-wraps a failure while reading the body as a 400: unwrap the size-cap case.
        if isinstance(exc.__cause__, BodyTooLarge):
            return problem_response(BODY_TOO_LARGE, request_id_var.get())
        phrase = (
            HTTPStatus(exc.status_code).phrase
            if exc.status_code in {s.value for s in HTTPStatus}
            else "Error"
        )
        spec = ProblemSpec(
            exc.status_code, phrase.lower().replace(" ", "_"), phrase, "The request was rejected."
        )
        return problem_response(spec, request_id_var.get(), headers=exc.headers)

    # -- endpoints ----------------------------------------------------------------------------

    @app.post("/research", response_model=ResearchResponse)
    async def research(body: ResearchBody, request: Request) -> ResearchResponse:
        current = get_deps(request)
        if research_slots.locked():
            log.warning("research_busy")
            raise ApiProblem(TOO_MANY_REQUESTS, headers={"Retry-After": RETRY_AFTER_BUSY})
        await research_slots.acquire()  # not locked => returns without yielding to the loop
        try:
            return await _run_research(current, body)
        finally:
            research_slots.release()

    async def _run_research(current: ApiDeps, body: ResearchBody) -> ResearchResponse:
        log.info(
            "research_start",
            extra={
                "fields": {
                    "situation": describe_text(body.situation),
                    "side": describe_label(body.side),
                }
            },
        )
        try:
            result = await run_in_threadpool(
                current.agent.run,
                ResearchRequest(
                    situation=body.situation, side=body.side.strip() or None, forum=body.forum
                ),
            )
        except Exception as exc:
            # Class name only: the message and traceback may hold user text, URLs or model output.
            problem = problem_for(exc)
            log.warning(
                "research_failed",
                extra={"fields": {"error": type(exc).__name__, "status": problem.spec.status}},
            )
            raise problem from None
        request_id_var.set(result.request_id)  # one id for the body, header and later log lines
        log.info(
            "research_done",
            extra={
                "fields": {
                    "supporting": len(result.supporting),
                    "opposing": len(result.opposing),
                    "notices": len(result.notices),
                    "usage": result.usage.model_dump(),
                }
            },
        )
        return result

    # -- /compare: REGISTERED ONLY when the operator enables it (else the route does not exist) ---

    if settings.enable_compare:

        @app.post("/compare", response_model=CompareResult)
        async def compare(body: ResearchBody, request: Request) -> CompareResult:
            current = get_deps(request)
            if current.comparer is None:  # enabled but not wired: fail closed, say nothing
                raise ApiProblem(INTERNAL)
            # A compare run is two engines' worth of work: it takes one of the SAME /research slots.
            if research_slots.locked():
                log.warning("compare_busy")
                raise ApiProblem(TOO_MANY_REQUESTS, headers={"Retry-After": RETRY_AFTER_BUSY})
            await research_slots.acquire()
            try:
                return await _run_compare(current.comparer, body)
            finally:
                research_slots.release()

    async def _run_compare(comparer: Comparer, body: ResearchBody) -> CompareResult:
        log.info(
            "compare_start",
            extra={
                "fields": {
                    "situation": describe_text(body.situation),
                    "side": describe_label(body.side),
                }
            },
        )
        try:
            result = await run_in_threadpool(
                comparer.run,
                ResearchRequest(
                    situation=body.situation, side=body.side.strip() or None, forum=body.forum
                ),
            )
            # The last gate: no baseline free text can leave. (The engine already checked that
            # verified items are store text; this re-checks the shape for any ``Comparer``.)
            check_report_shape(result.baseline)
        except Exception as exc:
            problem = problem_for(exc)
            log.warning(
                "compare_failed",
                extra={"fields": {"error": type(exc).__name__, "status": problem.spec.status}},
            )
            raise problem from None
        request_id_var.set(result.casescout.request_id)
        base = result.baseline
        log.info(
            "compare_done",
            extra={
                "fields": {
                    "supporting": len(result.casescout.supporting),
                    "opposing": len(result.casescout.opposing),
                    "baseline_total": base.items_total,
                    "baseline_verified": len(base.verified),
                    "baseline_failures": {k.value: v for k, v in base.failure_counts.items()},
                }
            },
        )
        return result

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        current = get_deps(request)

        def collect() -> dict[str, Any]:
            as_of = current.corpus.corpus_as_of()
            return {
                "status": "ok",
                "corpus_size": current.corpus.count_cases(),
                "corpus_as_of": as_of.isoformat() if as_of else None,
                "budget_remaining": {
                    name: current.budget.remaining(bucket, Priority.QUERY)
                    for name, bucket in BUDGET_BUCKETS.items()
                },
            }

        try:
            return await run_in_threadpool(collect)
        except Exception as exc:
            log.error("health_failed", extra={"fields": {"error": type(exc).__name__}})
            raise ApiProblem(INTERNAL) from None

    # The front end: a fixed allowlist of in-memory files (see ``api.static``), one route each.
    def register_asset(url: str, body: bytes, media_type: str) -> None:
        async def serve() -> Response:
            return Response(content=body, media_type=media_type)

        app.add_api_route(url, serve, methods=["GET", "HEAD"], include_in_schema=False)

    for asset_url, (asset_body, asset_type) in load_assets().items():
        register_asset(asset_url, asset_body, asset_type)

    return app
