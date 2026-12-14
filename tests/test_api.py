"""API contract tests (ARCHITECTURE §15 ``api`` row). The agent is faked: no model, no network."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_helpers import SITUATION, build
from casescout.agent import ResearchRequest
from casescout.api import ApiDeps, create_app
from casescout.api.middleware import CSP
from casescout.config import Settings
from casescout.domain import DISCLAIMER, ResearchResponse
from casescout.llm import LLMError, LLMOutputError
from casescout.retrieval import FilterViolation
from casescout.sources import ApiBudget, BudgetLimits
from casescout.sources.errors import (
    BudgetExhausted,
    DisallowedRequest,
    NotFound,
    SourceError,
)

SECRET = "sk-ant-SECRETKEY-do-not-log-0123456789"
CANARY = "ZQX-CANARY-7731 my client Jane Roe"
PROBLEM = "application/problem+json"


def make_settings(tmp_path, **kwargs) -> Settings:
    return Settings(
        **kwargs,
        _env_file=None,
        data_dir=tmp_path / "data",
        anthropic_api_key=SECRET,
        courtlistener_api_token="CLTOKEN" + "0" * 33,
        govinfo_api_key=SECRET + "-gov",
    )


@pytest.fixture
def caplog(caplog):
    """The ``casescout`` logger does not propagate to root (by design): attach caplog directly."""
    logger = logging.getLogger("casescout")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture
def world(tmp_path):
    w = build(tmp_path)
    yield w
    w.store.close()


@pytest.fixture
def canned(world) -> ResearchResponse:
    """A real, fully populated response (both lists, statutes) from the real agent on fakes."""
    out = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert out.supporting and out.opposing
    return out


class FakeAgent:
    def __init__(self, response=None, raises: Exception | None = None) -> None:
        self.response = response
        self.raises = raises
        self.calls: list[ResearchRequest] = []
        self.threads: set[int] = set()

    def run(self, request: ResearchRequest) -> ResearchResponse:
        self.calls.append(request)
        self.threads.add(threading.get_ident())
        if self.raises is not None:
            raise self.raises
        return self.response


def make_app(tmp_path, world, agent, **settings) -> tuple:
    budget = ApiBudget(tmp_path / "budget.sqlite3", BudgetLimits())
    app = create_app(
        make_settings(tmp_path, **settings),
        deps=ApiDeps(agent=agent, corpus=world.store, budget=budget),
    )
    return app, TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def fake(canned):
    return FakeAgent(canned)


@pytest.fixture
def client(tmp_path, world, fake):
    return make_app(tmp_path, world, fake)[1]


# -- contract ------------------------------------------------------------------------------


def test_research_happy_path_returns_the_full_response(client, fake, canned):
    r = client.post("/research", json={"situation": SITUATION, "side": "PLAINTIFF"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert body["disclaimer"] == DISCLAIMER
    assert body["supporting"] and body["opposing"]
    assert body["statutes"]
    for key in (
        "request_id",
        "issue",
        "unclassified_candidates",
        "notices",
        "verification",
        "usage",
        "corpus_as_of",
    ):
        assert key in body
    # The wire shape IS the domain model: it round-trips to the very object the agent returned.
    assert ResearchResponse.model_validate(body) == canned
    assert body["request_id"] == r.headers["x-request-id"]
    request = fake.calls[0]
    assert request.situation == SITUATION and request.side == "PLAINTIFF"


def test_research_runs_the_sync_agent_off_the_event_loop_thread(client, fake):
    main = threading.get_ident()
    assert client.post("/research", json={"situation": SITUATION}).status_code == 200
    assert fake.threads and main not in fake.threads


def test_blank_side_is_passed_as_none(client, fake):
    client.post("/research", json={"situation": SITUATION, "side": "  "})
    client.post("/research", json={"situation": SITUATION})
    assert [c.side for c in fake.calls] == [None, None]


def test_boundary_lengths_are_accepted(client, fake):
    r = client.post("/research", json={"situation": "x" * 4000, "side": "y" * 200})
    assert r.status_code == 200
    assert len(fake.calls[0].situation) == 4000 and len(fake.calls[0].side) == 200


# -- input limits --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "fields"),
    [
        ({"situation": CANARY + "x" * 4000}, ["situation"]),
        ({"situation": ""}, ["situation"]),
        ({"situation": "   \n"}, ["situation"]),
        ({"situation": CANARY, "side": "y" * 201}, ["side"]),
        ({"side": "PLAINTIFF"}, ["situation"]),
        ({"situation": CANARY, "evil_field": "x"}, ["body"]),
        ({"situation": 5}, ["situation"]),
    ],
)
def test_invalid_input_is_a_422_problem_and_the_agent_is_not_called(client, fake, payload, fields):
    r = client.post("/research", json=payload)
    assert r.status_code == 422
    assert r.headers["content-type"].startswith(PROBLEM)
    body = r.json()
    assert body["status"] == 422 and body["code"] == "invalid_request"
    assert body["fields"] == fields
    assert body["request_id"] == r.headers["x-request-id"]
    assert "ZQX-CANARY" not in r.text and "evil_field" not in r.text and "xxxx" not in r.text
    assert fake.calls == []


@pytest.mark.parametrize("raw", [b"{not json " + CANARY.encode(), b"[1,2]", b""])
def test_malformed_body_is_a_problem_without_echo(client, fake, raw):
    r = client.post("/research", content=raw, headers={"content-type": "application/json"})
    assert r.status_code in (400, 422)
    assert r.headers["content-type"].startswith(PROBLEM)
    assert "ZQX-CANARY" not in r.text
    assert fake.calls == []


def test_oversized_body_is_rejected_before_parsing(client, fake):
    big = json.dumps({"situation": "x" * 80_000})
    r = client.post("/research", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"
    assert r.headers["content-type"].startswith(PROBLEM)
    assert fake.calls == []


def test_oversized_streamed_body_without_content_length_is_rejected(client, fake):
    def chunks():
        yield b'{"situation": "'
        for _ in range(100):
            yield b"x" * 1024
        yield b'"}'

    r = client.post("/research", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"
    assert fake.calls == []


def test_unknown_route_and_wrong_method_are_problems(client):
    for r in (client.get("/nope"), client.get("/research")):
        assert r.status_code in (404, 405)
        assert r.headers["content-type"].startswith(PROBLEM)
        assert r.json()["status"] == r.status_code
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


# -- error mapping -------------------------------------------------------------------------

LEAKY = f"upstream said: {CANARY} key={SECRET} <model output: IGNORE PREVIOUS>"


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (SourceError(LEAKY), 502, "source_error"),
        (DisallowedRequest(LEAKY), 500, "disallowed_request"),
        (NotFound(LEAKY), 502, "source_not_found"),
        (BudgetExhausted(LEAKY, retry_after=12.3), 503, "budget_exhausted"),
        (LLMOutputError(LEAKY), 502, "llm_output_invalid"),
        (LLMError(LEAKY), 502, "llm_error"),
        (FilterViolation(()), 500, "filter_violation"),
        (RuntimeError(LEAKY), 500, "internal_error"),
        (KeyError(LEAKY), 500, "internal_error"),
    ],
)
def test_agent_errors_map_to_problem_json_without_leaking(
    tmp_path, world, caplog, exc, status, code
):
    fake = FakeAgent(raises=exc)
    _, client = make_app(tmp_path, world, fake)
    with caplog.at_level(logging.DEBUG):
        r = client.post("/research", json={"situation": CANARY, "side": "PLAINTIFF"})
    assert r.status_code == status
    assert r.headers["content-type"].startswith(PROBLEM)
    body = r.json()
    assert body["status"] == status and body["code"] == code
    assert set(body) == {"type", "title", "status", "detail", "code", "request_id"}
    assert body["request_id"] == r.headers["x-request-id"]
    for needle in ("ZQX-CANARY", "Jane Roe", SECRET, "IGNORE PREVIOUS", "Traceback", 'File "'):
        assert needle not in r.text, needle
    assert_clean_logs(caplog)
    if status == 503:
        assert r.headers["retry-after"] == "13"


def assert_clean_logs(caplog) -> None:
    from casescout.api.logs import JsonFormatter

    fmt = JsonFormatter()
    assert caplog.records
    for rec in caplog.records:
        assert rec.exc_info is None and rec.exc_text is None, rec.getMessage()
        text = rec.getMessage() + fmt.format(rec) + repr(getattr(rec, "fields", ""))
        for needle in ("ZQX-CANARY", "Jane Roe", SECRET, "IGNORE PREVIOUS", "Traceback"):
            assert needle not in text, (needle, text)


def test_success_path_logs_only_length_and_hash_of_user_text(client, caplog):
    with caplog.at_level(logging.DEBUG):
        r = client.post("/research", json={"situation": SITUATION, "side": "PLAINTIFF"})
    assert r.status_code == 200
    assert_clean_logs(caplog)
    started = [x for x in caplog.records if x.getMessage() == "research_start"]
    (fields,) = [x.fields for x in started]
    assert fields["situation"]["len"] == len(SITUATION)
    assert len(fields["situation"]["sha256"]) == 12
    assert "PLAINTIFF" not in repr(fields)
    # FIX 6: the short ``side`` is logged by length ONLY: an unkeyed hash of a guessable value is
    # reversible by a dictionary and links requests.
    assert fields["side"] == {"len": len("PLAINTIFF")}
    side_hash = hashlib.sha256(b"PLAINTIFF").hexdigest()
    for record in caplog.records:
        assert side_hash[:12] not in repr(getattr(record, "fields", "")) + record.getMessage()


def test_describe_label_is_length_only_and_describe_text_still_fingerprints():
    from casescout.api.logs import describe_label, describe_text

    assert describe_label("plaintiff") == {"len": 9}
    assert set(describe_text("a long situation")) == {"len", "sha256"}


def test_invalid_input_logs_no_user_text(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.post("/research", json={"situation": CANARY + "x" * 4000})
    assert_clean_logs(caplog)


def test_request_ids_are_server_generated_and_distinct(client):
    ids = {client.get("/health").headers["x-request-id"] for _ in range(3)}
    assert len(ids) == 3
    assert all(i.startswith("req_") and len(i) == 36 for i in ids)


# -- health, root, headers -----------------------------------------------------------------


def test_health_reports_corpus_and_remaining_budget(client, world):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["corpus_size"] == world.store.count_cases() >= 5
    assert body["corpus_as_of"] == world.store.corpus_as_of().isoformat()
    remaining = body["budget_remaining"]
    assert set(remaining) == {"courtlistener", "citation_lookup", "govinfo_api", "govinfo_www"}
    assert set(remaining["courtlistener"]) == {"minute", "hour", "day"}
    assert remaining["courtlistener"]["minute"] == BudgetLimits().per_minute
    assert all(isinstance(v, int) for w in remaining.values() for v in w.values())
    assert SECRET not in r.text and "CLTOKEN" not in r.text


def test_health_of_an_empty_corpus(tmp_path, fake):
    from casescout.store import MetadataStore

    with MetadataStore(tmp_path / "empty.sqlite3") as store:
        budget = ApiBudget(tmp_path / "b.sqlite3", BudgetLimits())
        app = create_app(
            make_settings(tmp_path), deps=ApiDeps(agent=fake, corpus=store, budget=budget)
        )
        body = TestClient(app).get("/health").json()
    assert body["corpus_size"] == 0 and body["corpus_as_of"] is None


def test_root_serves_the_page_with_the_disclaimer(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/html; charset=utf-8"
    assert DISCLAIMER in r.text
    assert "/static/app.js" in r.text and "/static/app.css" in r.text


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("GET", "/", {}),
        ("GET", "/static/app.js", {}),
        ("GET", "/static/app.css", {}),
        ("GET", "/health", {}),
        ("POST", "/research", {"json": {"situation": SITUATION}}),
        ("POST", "/research", {"json": {"situation": ""}}),
        ("GET", "/missing", {}),
    ],
)
def test_security_headers_on_every_response(client, method, path, kwargs):
    r = client.request(method, path, **kwargs)
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["cache-control"] == "no-store"


def test_csp_is_strict():
    directives = dict(d.strip().split(" ", 1) for d in CSP.split(";"))
    assert directives["default-src"] == "'self'"
    assert directives["script-src"] == "'self'"
    assert directives["object-src"] == "'none'" and directives["frame-ancestors"] == "'none'"
    assert "unsafe-inline" not in CSP and "unsafe-eval" not in CSP and "http" not in CSP


# -- static front end (Step 15) ---------------------------------------------------------------

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/app.css": ("app.css", "text/css; charset=utf-8"),
}


@pytest.mark.parametrize("url", sorted(STATIC_FILES))
def test_static_assets_are_served_with_type_hardening_and_the_exact_bytes(client, url):
    from casescout.api.static import STATIC_DIR

    name, media_type = STATIC_FILES[url]
    r = client.get(url)
    assert r.status_code == 200
    assert r.headers["content-type"] == media_type
    assert r.content == (STATIC_DIR / name).read_bytes()
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-request-id"].startswith("req_")


@pytest.mark.parametrize(
    "path",
    [
        "/static/../app.py",
        "/static/%2e%2e/app.py",
        "/static/%2E%2E/%2E%2E/api/app.py",
        "/static/..%2fapp.py",
        "/static/..%5capp.py",
        "/static/....//app.py",
        "/static//etc/passwd",
        "/static/app.js/",
        "/static/app.js%00.txt",
        "/static/./app.js/../../app.py",
        "/static/app.py",
        "/static/index.html",
        "/static/",
        "/static",
        "/web/static/app.js",
        "/src/casescout/api/app.py",
        "/../pyproject.toml",
    ],
)
def test_static_paths_outside_the_allowlist_are_refused(client, path):
    r = client.get(path, follow_redirects=False)
    if r.status_code in (307, 308):  # trailing-slash redirect: only ever onto an allowlisted URL
        assert r.headers["location"].removeprefix("http://testserver") in {
            "/static/app.js",
            "/static/app.css",
            "/",
        }
    else:
        assert r.status_code in (400, 404)
    for marker in ("create_app", "[project]", "root:", "<li>", "Index of"):
        assert marker not in r.text
    assert r.headers["content-security-policy"] == CSP  # refusals are hardened too


@pytest.mark.parametrize("url", sorted(STATIC_FILES))
def test_head_on_static_assets_has_the_headers_and_no_body(client, url):
    r = client.head(url)
    assert r.status_code == 200
    assert r.headers["content-type"] == STATIC_FILES[url][1]
    assert r.headers["content-security-policy"] == CSP
    assert r.content == b""


def test_static_routes_are_get_only_and_nothing_else_is_registered(client):
    assert client.post("/static/app.js").status_code == 405
    assert client.post("/").status_code == 405
    for gone in ("/docs", "/redoc", "/openapi.json", "/compare"):
        assert client.get(gone).status_code == 404


def test_static_requests_are_host_checked_and_still_hardened(client):
    r = client.get("/static/app.js", headers={"host": "evil.example"})
    assert r.status_code == 400
    assert r.headers["content-security-policy"] == CSP


def test_a_missing_front_end_file_fails_app_creation_loudly(tmp_path):
    from casescout.api.static import load_assets

    with pytest.raises(RuntimeError, match="front-end file missing"):
        load_assets(tmp_path)


def test_compare_off_by_default(client):
    assert client.post("/compare", json={"situation": "x"}).status_code == 404


# -- threading -----------------------------------------------------------------------------


def test_concurrent_research_requests_do_not_corrupt_or_error_the_store(tmp_path, caplog):
    """The REAL agent (fake model) behind the API, one file-backed store shared by every request
    and by the agent's own classifier pool: many simultaneous requests must all succeed, each
    thread must use its own SQLite connection, and the stance-cache writes must land intact."""
    world = build(tmp_path)
    try:
        app = create_app(
            make_settings(tmp_path, api_max_concurrent_research=16),
            deps=ApiDeps(
                agent=world.agent,
                corpus=world.store,
                budget=ApiBudget(tmp_path / "budget.sqlite3", BudgetLimits()),
            ),
        )
        conn_threads: dict[int, int] = {}
        real_state = world.store._state
        lock = threading.Lock()

        def spy():
            state = real_state()
            with lock:
                conn_threads.setdefault(id(state.conn), threading.get_ident())
                assert conn_threads[id(state.conn)] == threading.get_ident()  # never shared
            return state

        world.store._state = spy

        async def hammer(n: int) -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
                return await asyncio.gather(
                    *[
                        c.post(
                            "/research",
                            json={"situation": f"{SITUATION} variant {i}", "side": "PLAINTIFF"},
                        )
                        for i in range(n)
                    ]
                )

        with caplog.at_level(logging.INFO):
            responses = asyncio.run(hammer(12))
        assert [r.status_code for r in responses] == [200] * 12, [r.text[:200] for r in responses]
        ids = {r.json()["request_id"] for r in responses}
        assert len(ids) == 12
        for r in responses:
            assert ResearchResponse.model_validate(r.json()).supporting
        assert len(conn_threads) > 1  # several threads, each with its own connection
        world.store._state = real_state
        store = world.store
        assert store._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        # 5 seeded + the one lookup-confirmed case every request fetched and upserted concurrently.
        assert store.count_cases() == 6
        cached = store._conn.execute("SELECT COUNT(*) FROM stance_cache").fetchone()[0]
        assert cached >= 1
        assert not [x for x in caplog.records if x.levelno >= logging.WARNING]
    finally:
        world.store.close()


# -- hardening (F1-F4 and nits) --------------------------------------------------------------


def test_fastapi_builtin_telemetry_is_off_even_with_otlp_configured(tmp_path, world, monkeypatch):
    """FastAPI's native OpenTelemetry records exception messages, stack traces and the request
    body and exports them to any OTLP endpoint: it must be fully disabled."""
    from fastapi import FastAPI
    from opentelemetry.trace import NoOpTracerProvider

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector.invalid:4318")
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    app, client = make_app(tmp_path, world, FakeAgent(raises=RuntimeError(LEAKY)))
    cfg = app._telemetry
    assert [cfg[k] for k in ("tracing", "metrics", "logs", "operation_spans")] == [False] * 4
    assert cfg["auto_configure"] is False
    assert app._native_telemetry.enabled() is False
    # Control: with the same explicit provider the library DOES switch on unless told otherwise.
    control = FastAPI(telemetry={"tracer_provider": NoOpTracerProvider()})
    assert control._native_telemetry.enabled() is True
    from casescout.api.app import TELEMETRY_OFF

    off = FastAPI(telemetry={**TELEMETRY_OFF, "tracer_provider": NoOpTracerProvider()})
    assert off._native_telemetry.enabled() is False
    # And an error request flows through without touching it.
    assert client.post("/research", json={"situation": CANARY}).status_code == 500


class LoggingAgent(FakeAgent):
    """Logs the way the real agent does (``log.exception`` -> a traceback quoting model output)."""

    def run(self, request):
        try:
            raise RuntimeError(LEAKY)
        except RuntimeError:
            logging.getLogger("casescout.agent.classify").exception("classify crashed")
        return super().run(request)


def test_logs_do_not_propagate_so_a_root_handler_never_sees_tracebacks(
    tmp_path, world, capsys, caplog
):
    import io

    sink = io.StringIO()
    root_handler = logging.StreamHandler(sink)
    root = logging.getLogger()
    root.addHandler(root_handler)
    old = root.level
    root.setLevel(logging.DEBUG)
    try:
        agent = LoggingAgent(raises=RuntimeError(LEAKY))
        _, client = make_app(tmp_path, world, agent)
        r = client.post("/research", json={"situation": CANARY, "side": "PLAINTIFF"})
    finally:
        root.removeHandler(root_handler)
        root.setLevel(old)
    assert r.status_code == 500
    assert logging.getLogger("casescout").propagate is False
    leaked = sink.getvalue()  # other libraries' lines (asyncio, httpx) may be here; casescout's not
    for needle in ("classify crashed", "Traceback", "ZQX-CANARY", "RuntimeError", "casescout"):
        assert needle not in leaked, needle
    seen = capsys.readouterr()
    for stream in (seen.err, seen.out):
        # (the class name alone is allowed in our own JSON line; messages and tracebacks are not)
        for needle in ("Traceback", "ZQX-CANARY", SECRET, "IGNORE PREVIOUS"):
            assert needle not in stream, needle


def test_escape_outside_the_endpoint_is_caught_by_the_middleware(tmp_path, world, caplog, capsys):
    """A route that blows up outside ``/research``'s own handling reaches the last-resort catch in
    ``HardeningMiddleware``: a problem 500 with CSP + a matching request id, and no leak."""
    app, _ = make_app(tmp_path, world, FakeAgent())

    @app.get("/boom")
    async def boom():
        raise RuntimeError(LEAKY)

    client = TestClient(app, raise_server_exceptions=False)
    with caplog.at_level(logging.DEBUG):
        r = client.get("/boom")
    assert r.status_code == 500
    assert r.headers["content-type"].startswith(PROBLEM)
    body = r.json()
    assert body["code"] == "internal_error" and body["request_id"] == r.headers["x-request-id"]
    assert body["request_id"].startswith("req_")
    assert r.headers["content-security-policy"] == CSP
    for needle in (
        "ZQX-CANARY",
        "Jane Roe",
        SECRET,
        "IGNORE PREVIOUS",
        "Traceback",
        "RuntimeError",
    ):
        assert needle not in r.text, needle
    assert_clean_logs(caplog)
    assert [x.fields["error"] for x in caplog.records if x.getMessage() == "unhandled_error"] == [
        "RuntimeError"
    ]
    seen = capsys.readouterr()
    assert "Traceback" not in seen.err + seen.out and "ZQX" not in seen.err + seen.out


def test_a_disallowed_host_header_is_rejected_with_security_headers(client, fake):
    r = client.post(
        "/research", json={"situation": SITUATION}, headers={"host": "evil.example.com"}
    )
    assert r.status_code == 400
    assert r.headers["content-security-policy"] == CSP
    assert fake.calls == []
    for host in ("127.0.0.1:8000", "localhost:8000", "testserver"):
        assert client.get("/health", headers={"host": host}).status_code == 200
    assert client.get("/health", headers={"host": "localhost.evil.com"}).status_code == 400


class BlockingAgent(FakeAgent):
    def __init__(self, response) -> None:
        super().__init__(response)
        self.release = threading.Event()
        self.entered = threading.Semaphore(0)

    def run(self, request):
        self.entered.release()
        assert self.release.wait(10), "test never released the agent"
        return super().run(request)


def test_research_beyond_the_concurrency_limit_gets_a_429_not_a_hang(
    tmp_path, world, canned, caplog
):
    agent = BlockingAgent(canned)
    app, _ = make_app(tmp_path, world, agent, api_max_concurrent_research=2)
    assert app.state.deps.agent is agent

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            post = lambda text: c.post("/research", json={"situation": text})  # noqa: E731
            running = [asyncio.create_task(post(f"{CANARY} {i}")) for i in range(2)]
            for _ in range(2):  # both slots are held by agent threads
                assert await asyncio.to_thread(agent.entered.acquire, True, 10)
            refused = await asyncio.wait_for(post(CANARY + " third"), timeout=5)
            health = await asyncio.wait_for(c.get("/health"), timeout=5)  # loop still responsive
            agent.release.set()
            done = await asyncio.gather(*running)
            again = await post("after the burst")  # slots were released
            return refused, health, done, again

    with caplog.at_level(logging.DEBUG):
        refused, health, done, again = asyncio.run(scenario())
    assert refused.status_code == 429
    assert refused.headers["content-type"].startswith(PROBLEM)
    assert refused.headers["retry-after"] == "10"
    assert refused.json()["code"] == "too_many_requests"
    assert refused.headers["content-security-policy"] == CSP
    assert "ZQX-CANARY" not in refused.text
    assert health.status_code == 200
    assert [r.status_code for r in done] == [200, 200]
    assert again.status_code == 200
    assert len(agent.calls) == 3  # the refused one never reached the agent
    assert_clean_logs(caplog)


def test_a_failing_run_releases_its_concurrency_slot(tmp_path, world):
    agent = FakeAgent(raises=SourceError(LEAKY))
    _, client = make_app(tmp_path, world, agent, api_max_concurrent_research=1)
    codes = [client.post("/research", json={"situation": SITUATION}).status_code for _ in range(3)]
    assert codes == [502, 502, 502]  # never 429: each failure freed the single slot


def test_one_request_id_across_header_body_and_every_log_line(tmp_path):
    from casescout.api.logs import JsonFormatter, request_id_var

    class Stamp(logging.Handler):
        """Formats at emit time, when the request contextvar is still bound."""

        def __init__(self) -> None:
            super().__init__(logging.INFO)
            self.lines: list[dict] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.lines.append(json.loads(JsonFormatter().format(record)))

    world = build(tmp_path, id_factory=lambda: request_id_var.get())
    stamp = Stamp()
    logger = logging.getLogger("casescout")
    logger.addHandler(stamp)
    try:
        _, client = make_app(tmp_path, world, world.agent)
        r = client.post("/research", json={"situation": SITUATION, "side": "PLAINTIFF"})
    finally:
        logger.removeHandler(stamp)
        world.store.close()
    assert r.status_code == 200
    rid = r.headers["x-request-id"]
    assert r.json()["request_id"] == rid
    events = {line["event"] for line in stamp.lines}
    assert {"research_start", "research_done", "http"} <= events
    assert {line["request_id"] for line in stamp.lines} == {rid}


def test_build_deps_gives_the_agent_a_request_scoped_id_factory(tmp_path, monkeypatch):
    import re
    import types

    import casescout.api.app as api_app
    from casescout.api.logs import request_id_var
    from casescout.domain import REQUEST_ID_PATTERN

    captured = {}

    def fake_build(settings, **kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(agent=FakeAgent(), store=None, close=lambda: None)

    monkeypatch.setattr(api_app, "build_research_agent", fake_build)
    api_app.build_deps(make_settings(tmp_path))
    factory = captured["id_factory"]
    token = request_id_var.set("req_" + "ab" * 16)
    try:
        assert factory() == "req_" + "ab" * 16  # inside a request: the middleware's id
    finally:
        request_id_var.reset(token)
    fallback = factory()  # outside a request: still a valid, fresh response id
    assert re.fullmatch(REQUEST_ID_PATTERN, fallback) and fallback != factory()


def test_json_log_fields_cannot_overwrite_reserved_keys():
    from casescout.api.logs import JsonFormatter

    rec = logging.LogRecord("casescout.x", logging.INFO, "f", 1, "real-event", (), None)
    rec.fields = {"event": "spoofed", "request_id": "spoofed", "level": "FAKE", "n": 1}
    out = json.loads(JsonFormatter().format(rec))
    assert out["event"] == "real-event" and out["level"] == "INFO"
    assert out["request_id"] != "spoofed"
    assert (
        out["field_event"] == "spoofed" and out["field_request_id"] == "spoofed" and out["n"] == 1
    )


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "status"),
    [
        ("POST", "/research", {"content": '{"situation": "' + "x" * 80_000 + '"}'}, 413),
        ("GET", "/research", {}, 405),
        ("DELETE", "/health", {}, 405),
    ],
)
def test_security_headers_on_413_and_405(client, method, path, kwargs, status):
    r = client.request(method, path, headers={"content-type": "application/json"}, **kwargs)
    assert r.status_code == status
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-request-id"] == r.json()["request_id"]


@pytest.mark.parametrize("retry_after", [None, -5.0])
def test_budget_exhausted_without_a_usable_retry_after_has_no_header(tmp_path, world, retry_after):
    exc = BudgetExhausted(LEAKY, retry_after=retry_after)
    _, client = make_app(tmp_path, world, FakeAgent(raises=exc))
    r = client.post("/research", json={"situation": SITUATION})
    assert r.status_code == 503 and r.json()["code"] == "budget_exhausted"
    assert "retry-after" not in r.headers


# -- composition ---------------------------------------------------------------------------


def test_create_app_without_deps_builds_nothing_until_startup(tmp_path):
    app = create_app(make_settings(tmp_path))
    assert app.state.deps is None  # nothing heavy at import/creation time
    r = TestClient(app, raise_server_exceptions=False).get("/health")  # lifespan not run
    assert r.status_code == 500 and r.json()["code"] == "internal_error"


def test_lifespan_builds_and_closes_the_real_deps(tmp_path, monkeypatch):
    import casescout.api.app as api_app

    closed = []
    monkeypatch.setattr(
        api_app,
        "build_deps",
        lambda s: ApiDeps(
            agent=FakeAgent(),
            corpus=None,
            budget=None,
            close=lambda: closed.append(1),  # type: ignore[arg-type]
        ),
    )
    app = create_app(make_settings(tmp_path))
    with TestClient(app):
        assert app.state.deps is not None and not closed
    assert closed == [1]


@pytest.mark.live
def test_live_api_against_a_real_agent_from_settings():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    settings = Settings()
    if not settings.metadata_db_file.exists():
        pytest.skip("no local corpus: run `python -m casescout.ingest` first")
    with TestClient(create_app(settings)) as client:
        health = client.get("/health").json()
        assert health["corpus_size"] > 0
        r = client.post(
            "/research",
            json={
                "situation": "I represent a plaintiff injured when a police officer used force "
                "during an arrest in Florida; the officer claims qualified immunity.",
                "side": "PLAINTIFF",
            },
        )
    assert r.status_code == 200
    body = ResearchResponse.model_validate(r.json())
    assert body.disclaimer == DISCLAIMER


def test_no_route_fingerprints_the_side():
    """Both ``/research`` and ``/compare`` log ``side`` with ``describe_label`` (length only)."""
    import inspect

    import casescout.api.app as app_module

    source = inspect.getsource(app_module)
    assert "describe_text(body.side)" not in source
    assert source.count("describe_label(body.side)") == 2
