"""Credential hygiene, file permissions, size bounds, concurrency, and wait-hint parsing."""

import logging
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import traceback
from datetime import UTC, datetime, timedelta
from io import StringIO

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from casescout.config import Settings
from casescout.sources import (
    ApiBudget,
    BudgetExhausted,
    BudgetLimits,
    CourtListenerClient,
    HttpCache,
    HttpGateway,
    InvalidTokenError,
    Priority,
    RemoteQuery,
    SourceError,
)
from casescout.sources.budget import CL_API, CL_LOOKUP, Charge
from casescout.sources.http import CL_HOST, Credential, configure_logging, parse_wait_seconds
from conftest import CL, GENEROUS, T0, TOKEN, FakeClock, FakeServer, json_response


def _debug_everything(caplog):
    for name in ("", "httpx", "httpcore", "casescout"):
        caplog.set_level(logging.DEBUG, logger=name)


# -- D. credentials ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_var", ["COURTLISTENER_API_TOKEN", "GOVINFO_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"]
)
def test_settings_reserve_error_hides_input_in_tracebacks_and_logs(monkeypatch, caplog, env_var):
    for name in (
        "COURTLISTENER_API_TOKEN",
        "GOVINFO_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    secret = "SecretCanary1234"
    monkeypatch.setenv(env_var, secret)
    monkeypatch.setenv("CASESCOUT_CL_QUERY_RESERVE", "125")
    monkeypatch.setenv("CASESCOUT_CL_PER_DAY", "125")
    try:
        Settings(_env_file=None)
    except ValidationError as exc:
        assert "CASESCOUT_CL_QUERY_RESERVE must be below" in str(exc)
        logging.getLogger(__name__).exception("Invalid configuration")
        formatted = str(exc) + repr(exc) + traceback.format_exc()
    else:
        pytest.fail("expected an invalid reserve to raise ValidationError")
    assert "input_value" not in formatted
    assert secret not in formatted and secret not in caplog.text


def test_malformed_token_appears_in_no_traceback_or_log(make_harness, caplog):
    _debug_everything(caplog)
    secret = "SECRETVALUE-not-a-token with spaces"
    h = make_harness(token=secret)
    with pytest.raises(InvalidTokenError) as info:
        h.client.get_cluster(1)
    rendered = "".join(traceback.format_exception(info.value))
    assert secret not in rendered and "SECRETVALUE" not in rendered
    assert "SECRETVALUE" not in caplog.text
    assert "SECRETVALUE" not in repr(h.client) + str(info.value)
    assert h.server.requests == []


@pytest.mark.parametrize(
    "token",
    ["", "short", "x" * 65, "has-hyphen-" + "a" * 30, "has space " + "a" * 30, "tok\nen" * 10],
)
def test_token_syntax_is_validated(make_harness, token):
    h = make_harness(token=token)
    with pytest.raises(SourceError):
        h.client.get_cluster(1)
    assert h.server.requests == []


def test_valid_token_never_logged_even_with_debug_on_every_logger(h, caplog):
    _debug_everything(caplog)
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    h.server.on("GET", "/api/rest/v4/search/", json_response({"results": []}))
    h.server.on("GET", "/api/rest/v4/clusters/2/", httpx.Response(401))
    h.client.get_cluster(1)
    h.client.get_cluster(1)  # cache hit path
    h.client.search(RemoteQuery.from_terms(["qualified_immunity"]), max_pages=2)
    with pytest.raises(SourceError) as info:
        h.client.get_cluster(2)
    assert TOKEN not in caplog.text
    assert TOKEN not in "".join(traceback.format_exception(info.value))


def test_govinfo_does_not_receive_courtlistener_authorization(h):
    path = "/link/uscode/42/1983"
    h.server.on("GET", path, json_response({}))
    h.client._gw.request(
        "GET",
        f"https://www.govinfo.gov{path}",
        credential=Credential(f"https://{CL_HOST}", "Authorization", SecretStr(f"Token {TOKEN}")),
        parse=httpx.Response.json,
    )
    assert h.server.paths() == [path]
    assert "authorization" not in h.server.requests[0].headers


def test_httpx_request_log_with_full_urls_is_suppressed(h, caplog):
    """httpx logs 'HTTP Request: GET <full url>' at INFO; that would leak queries and cursors."""
    _debug_everything(caplog)
    h.server.on("GET", "/api/rest/v4/search/", json_response({"results": []}))
    h.client.search(RemoteQuery.from_terms(["qualified_immunity"]))
    assert "HTTP Request" not in caplog.text
    assert "qualified" not in caplog.text
    assert "search" not in " ".join(r.getMessage() for r in caplog.records if r.name == "httpx")


def test_import_does_not_configure_logging():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import logging
before = [(logging.getLogger(name).level, list(logging.getLogger(name).filters))
          for name in ("httpx", "httpcore")]
import casescout.sources.http
after = [(logging.getLogger(name).level, list(logging.getLogger(name).filters))
         for name in ("httpx", "httpcore")]
assert before == after
""",
        ],
        check=True,
        timeout=10,
    )


def test_configure_logging_drops_child_wire_records_on_output_handlers(caplog):
    child = logging.getLogger("httpcore.http11")
    output = StringIO()
    handler = logging.StreamHandler(output)
    child.addHandler(handler)
    try:
        configure_logging()
        caplog.set_level(logging.DEBUG, logger=child.name)
        child.debug(
            "receive_response_headers.complete Location: %s", f"{CL}/search/?cursor={TOKEN}"
        )
        child.warning("Authorization: Token %s", TOKEN)
        logging.getLogger(__name__).warning("safe diagnostic")
        assert output.getvalue() == ""
        assert TOKEN not in caplog.text and "cursor=" not in caplog.text
        assert "safe diagnostic" in caplog.text
    finally:
        child.removeHandler(handler)
        handler.close()


def test_our_logs_have_no_query_strings_or_user_text(h, caplog):
    _debug_everything(caplog)
    h.server.on("GET", "/api/rest/v4/search/", json_response({"results": []}))
    h.client.search(RemoteQuery.from_terms(["qualified_immunity"]))
    h.client.search(RemoteQuery.from_terms(["qualified_immunity"]))
    assert "qualified" not in caplog.text and "type=o" not in caplog.text


# -- J. file permissions -----------------------------------------------------------------------------


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_data_dir_is_0700_and_sqlite_files_0600_including_wal_and_shm(tmp_path):
    old = os.umask(0o022)
    try:
        data = tmp_path / "fresh" / "data"
        cache = HttpCache(data / "http_cache.sqlite3")
        budget = ApiBudget(data / "api_budget.sqlite3")
        # A concurrent reader keeps the -wal/-shm files alive while we write.
        reader = sqlite3.connect(data / "api_budget.sqlite3")
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM api_budget").fetchall()
        budget.acquire([Charge(CL_API, 1)], Priority.QUERY)
        cache.put("k", httpx.Response(200, content=b"{}"), timedelta(days=1))
        modes = {f.name: _mode(f) for f in sorted(data.iterdir())}  # while -wal/-shm exist
        reader.close()
    finally:
        os.umask(old)
    assert {"http_cache.sqlite3", "api_budget.sqlite3"} <= set(modes)
    assert any(n.endswith("-wal") for n in modes)
    for name, mode in modes.items():
        assert mode == 0o600, name
    assert _mode(data) == 0o700
    assert _mode(data.parent) == 0o700


def test_factory_tightens_the_apps_data_dir(monkeypatch, tmp_path):
    from casescout.config import Settings
    from casescout.sources.factory import build_courtlistener_client

    data = tmp_path / "data"
    data.mkdir(mode=0o755)
    data.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASESCOUT_DATA_DIR", str(data))
    monkeypatch.setenv("COURTLISTENER_API_TOKEN", TOKEN)
    build_courtlistener_client(Settings(), priority=Priority.QUERY)
    assert _mode(data) == 0o700
    assert _mode(data / "http_cache.sqlite3") == 0o600


# -- I. size bounds ---------------------------------------------------------------------------------------


def test_oversized_response_is_an_error_and_is_not_cached(make_harness):
    h = make_harness(GENEROUS, max_response_bytes=500, max_opinion_bytes=5000)
    big = {"id": 1, "case_name": "x" * 2000}
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response(big))
    with pytest.raises(SourceError, match="limit"):
        h.client.get_cluster(1)
    assert len(h.server.requests) == 1  # not retried
    assert h.cache.total_bytes() == 0


def test_opinions_get_a_larger_limit_than_other_endpoints(make_harness):
    h = make_harness(GENEROUS, max_response_bytes=500, max_opinion_bytes=5000)
    h.server.on(
        "GET",
        "/api/rest/v4/opinions/1/",
        json_response({"id": 1, "html_with_citations": "<p>" + "x" * 3000 + "</p>"}),
    )
    assert len(h.client.get_opinion(1).html_with_citations) > 3000


def test_limit_counts_raw_bytes_across_chunks(tmp_path):
    clock = FakeClock()
    budget = ApiBudget(tmp_path / "b", GENEROUS, clock=clock, sleep=clock.sleep, monotonic=clock)

    class Chunked(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(10):
                yield b" " * 200

    transport = httpx.MockTransport(lambda r: httpx.Response(200, stream=Chunked()))
    gw = HttpGateway(budget=budget, transport=transport)
    with pytest.raises(SourceError, match="limit"):
        gw.request("GET", f"{CL}/clusters/1/", max_bytes=1000, parse=lambda r: r)
    gw.close()


def test_gzip_response_is_refused_before_the_stream_is_read(h):
    class MustNotRead(httpx.SyncByteStream):
        def __iter__(self):
            pytest.fail("compressed response must not be read or decoded")

    def gzip_response(request):
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=MustNotRead())

    h.server.on("GET", "/api/rest/v4/clusters/1/", gzip_response)
    with pytest.raises(SourceError, match="Content-Encoding"):
        h.client.get_cluster(1)
    assert len(h.server.requests) == 1 and h.cache.total_bytes() == 0


# -- K. concurrency ---------------------------------------------------------------------------------------


def test_identical_in_flight_requests_are_coalesced(make_harness):
    h = make_harness(GENEROUS)
    started, release = threading.Event(), threading.Event()

    def slow(request):
        started.set()
        release.wait(5)
        return json_response({"id": 1})

    h.server.on("GET", "/api/rest/v4/clusters/1/", slow)
    results, errors = [], []

    def call():
        try:
            results.append(h.client.get_cluster(1).id)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    first = threading.Thread(target=call)
    first.start()
    assert started.wait(5)
    second = threading.Thread(target=call)
    second.start()
    time.sleep(0.3)  # let the second caller reach the in-flight table
    release.set()
    first.join(5)
    second.join(5)
    assert errors == [] and results == [1, 1]
    assert len(h.server.requests) == 1
    assert h.budget.remaining()["minute"] == 99


def test_followers_get_the_leaders_error(make_harness):
    h = make_harness(GENEROUS)
    started, release = threading.Event(), threading.Event()

    def slow(request):
        started.set()
        release.wait(5)
        return httpx.Response(400, json={"detail": "bad"})

    h.server.on("GET", "/api/rest/v4/clusters/1/", slow)
    errors = []

    def call():
        try:
            h.client.get_cluster(1)
        except SourceError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=call)]
    threads[0].start()
    assert started.wait(5)
    threads.append(threading.Thread(target=call))
    threads[1].start()
    time.sleep(0.3)
    release.set()
    for t in threads:
        t.join(5)
    assert len(errors) == 2 and len(h.server.requests) == 1


def test_coalesced_query_follower_is_bounded_by_its_own_deadline(make_harness):
    limits = BudgetLimits(query_max_wait=0.05)
    h = make_harness(limits)
    started, release = threading.Event(), threading.Event()
    results = []

    def slow(request):
        started.set()
        release.wait(2)  # safety timeout even if the regression makes the follower block
        return json_response({"id": 1})

    h.server.on("GET", "/api/rest/v4/clusters/1/", slow)
    leader = threading.Thread(target=lambda: results.append(h.client.get_cluster(1).id))
    leader.start()
    try:
        assert started.wait(2)
        with pytest.raises(BudgetExhausted) as info:
            h.client.get_cluster(1)
        assert info.value.window == "deadline" and results == []
    finally:
        release.set()
        leader.join(3)
    assert results == [1] and len(h.server.requests) == 1


def test_cache_is_rechecked_after_the_budget_wait_and_the_reservation_returned(tmp_path):
    clock = FakeClock()
    cache = HttpCache(tmp_path / "c.sqlite3", clock=clock)
    server = FakeServer()
    target = httpx.Request("GET", f"{CL}/clusters/1/")

    def sleep(seconds):  # while we wait for budget, "another process" fills the cache
        clock.sleep(seconds)
        cache.put(HttpCache.key_for(target), httpx.Response(200, json={"id": 1}), timedelta(days=1))

    budget = ApiBudget(
        tmp_path / "b.sqlite3", BudgetLimits(), clock=clock, sleep=sleep, monotonic=clock
    )
    for _ in range(5):
        budget.acquire([Charge(CL_API, 1)], Priority.INGEST)
    gateway = HttpGateway(
        budget=budget,
        cache=cache,
        priority=Priority.INGEST,
        transport=server.transport,
        clock=clock,
        sleep=sleep,
    )
    client = CourtListenerClient(gateway, token=TOKEN)
    assert client.get_cluster(1).id == 1
    assert server.requests == []  # nothing sent
    assert budget.remaining(CL_API, Priority.INGEST)["minute"] == 5  # reservation returned


# -- L. wait-hint parsing gaps ---------------------------------------------------------------------------


def _resp(headers=None, body=None):
    return (
        httpx.Response(429, headers=headers or {}, json=body)
        if body is not None
        else (httpx.Response(429, headers=headers or {}))
    )


def test_retry_after_http_date_form():
    when = datetime.fromtimestamp(T0 + 10, UTC).strftime("%a, %d %b %Y %H:%M:%S GMT")
    seconds, until = parse_wait_seconds(_resp({"Retry-After": when}), T0)
    assert seconds == pytest.approx(10)
    assert until == datetime.fromtimestamp(T0 + 10, UTC)


def test_retry_after_http_date_in_the_past_is_zero():
    seconds, _ = parse_wait_seconds(_resp({"Retry-After": "Wed, 01 Jan 2020 00:00:00 GMT"}), T0)
    assert seconds == 0.0


@pytest.mark.parametrize("header", ["soon", "", "-5", "1e", "inf", "1e99", "Tue, 99 Foo 2020"])
def test_invalid_retry_after_falls_back_to_the_body_then_to_nothing(header):
    assert parse_wait_seconds(_resp({"Retry-After": header}), T0) == (None, None)
    until = datetime.fromtimestamp(T0 + 30, UTC)
    body = {"wait_until": until.isoformat()}
    seconds, when = parse_wait_seconds(_resp({"Retry-After": header}, body), T0)
    assert seconds == pytest.approx(30) and when == until


@pytest.mark.parametrize(
    "body", [{"wait_until": "not a date"}, {"wait_until": 5}, {"wait_until": None}, [1, 2], "x"]
)
def test_invalid_wait_until_bodies_yield_no_hint(body):
    assert parse_wait_seconds(_resp(body=body), T0) == (None, None)


def test_naive_wait_until_is_treated_as_utc():
    naive = datetime.fromtimestamp(T0 + 20, UTC).replace(tzinfo=None).isoformat()
    seconds, when = parse_wait_seconds(_resp(body={"wait_until": naive}), T0)
    assert seconds == pytest.approx(20) and when.tzinfo is not None


def test_non_json_429_body_yields_no_hint():
    assert parse_wait_seconds(httpx.Response(429, text="<html>"), T0) == (None, None)


def test_unusable_429_hint_uses_a_short_fixed_pause_then_retries(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(429, headers={"Retry-After": "garbage"}),
        json_response({"id": 1}),
    )
    assert h.client.get_cluster(1).id == 1
    assert h.clock.sleeps == [5.0]


def test_lookup_bucket_constant_is_distinct():
    assert CL_API != CL_LOOKUP
