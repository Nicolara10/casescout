import sqlite3
from contextlib import closing
from datetime import timedelta

import httpx
import pytest

from casescout.sources import (
    BudgetLimits,
    DisallowedRequest,
    HttpCache,
    HttpGateway,
    RemoteQuery,
    SourceError,
)
from casescout.sources.cache import (
    TTL_CITATION_LOOKUP,
    TTL_CLUSTER,
    TTL_GOVINFO,
    TTL_OPINION,
    TTL_OPINIONS_CITED,
    TTL_SEARCH,
    CachedResponse,
)
from conftest import CL, GENEROUS, T0, FakeClock, json_response, load_fixture


def query():
    return RemoteQuery.from_terms(["qualified_immunity"])


def key(url, method="GET", **kw):
    return HttpCache.key_for(httpx.Request(method, url, **kw))


def test_ttl_constants_match_adr():
    assert timedelta(days=180) == TTL_OPINION
    assert timedelta(days=30) == TTL_CLUSTER
    assert TTL_SEARCH == TTL_OPINIONS_CITED == timedelta(days=7)
    assert TTL_CITATION_LOOKUP == TTL_GOVINFO == timedelta(days=30)


def test_hit_miss_and_no_budget_spent_on_hit(h):
    h.server.on("GET", "/api/rest/v4/clusters/900001/", json_response(load_fixture("cluster.json")))
    before = h.budget.remaining()
    assert h.client.get_cluster(900001).id == 900001
    after_first = h.budget.remaining()
    assert after_first["minute"] == before["minute"] - 1
    assert h.client.get_cluster(900001).id == 900001
    assert len(h.server.requests) == 1
    assert h.budget.remaining() == after_first  # cache hit consumed nothing


def test_hit_survives_even_when_budget_is_gone(make_harness):
    h = make_harness(BudgetLimits(per_minute=1, per_hour=1, per_day=2, query_reserve=0))
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    h.client.get_cluster(1)
    assert h.client.get_cluster(1).id == 1  # would raise BudgetExhausted if it hit the network


BODIES = {
    "/api/rest/v4/clusters/1/": ({"id": 1}, lambda c: c.get_cluster(1), TTL_CLUSTER),
    "/api/rest/v4/opinions/1/": ({"id": 1}, lambda c: c.get_opinion(1), TTL_OPINION),
    "/api/rest/v4/search/": ({"results": []}, lambda c: c.search(query()), TTL_SEARCH),
    "/api/rest/v4/opinions-cited/": (
        {"results": []},
        lambda c: list(c.opinions_cited(citing_opinion=1)),
        TTL_OPINIONS_CITED,
    ),
}


@pytest.mark.parametrize("path", list(BODIES))
def test_ttl_expiry_per_endpoint(h, path):
    body, call, ttl = BODIES[path]
    h.server.on("GET", path, json_response(body))
    call(h.client)
    call(h.client)
    assert len(h.server.requests) == 1
    h.clock.advance(ttl.total_seconds() - 1)
    call(h.client)
    assert len(h.server.requests) == 1  # still fresh one second before expiry
    h.clock.advance(2)
    call(h.client)
    assert len(h.server.requests) == 2  # expired: refetched


def test_server_cache_headers_are_ignored(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        json_response({"id": 1}, headers={"cache-control": "no-cache, max-age=0"}),
    )
    h.client.get_cluster(1)
    h.client.get_cluster(1)
    assert len(h.server.requests) == 1


def test_key_ignores_auth_and_param_order():
    a = httpx.Request("GET", f"{CL}/search/?b=2&a=1", headers={"Authorization": "Token one"})
    b = httpx.Request("GET", f"{CL}/search/?a=1&b=2", headers={"Authorization": "Token two"})
    assert HttpCache.key_for(a) == HttpCache.key_for(b)


def test_key_distinguishes_method_url_params_and_body():
    keys = {
        key(f"{CL}/citation-lookup/", "POST", data={"text": "a"}),
        key(f"{CL}/citation-lookup/", "POST", data={"text": "b"}),
        key(f"{CL}/clusters/1/"),
        key(f"{CL}/clusters/2/"),
        key(f"{CL}/opinions/1/?fields=id"),
        key(f"{CL}/opinions/1/?fields=type"),
    }
    assert len(keys) == 6


def test_key_rejects_ambiguous_targets():
    with pytest.raises(DisallowedRequest):
        key(f"{CL}/search/?q=a&q=b")
    with pytest.raises(DisallowedRequest):
        key(f"{CL}/opinions/1%2F/")


def test_cache_shared_across_tokens(make_harness):
    h = make_harness(token="A" * 40)
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    h.client.get_cluster(1)
    h.client._token = type(h.client._token)("B" * 40)
    h.client.get_cluster(1)
    assert len(h.server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_failures_are_never_cached(h, status):
    h.server.on(
        "GET", "/api/rest/v4/clusters/1/", httpx.Response(status, headers={"retry-after": "1"})
    )
    with pytest.raises(SourceError):
        h.client.get_cluster(1)
    assert h.cache.get(key(f"{CL}/clusters/1/")) is None
    # A later success is fetched from the network, not served from a poisoned entry.
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    n = len(h.server.requests)
    h.client.get_cluster(1)
    assert len(h.server.requests) == n + 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 404, 400, 201])
def test_cache_put_refuses_non_200_directly(tmp_path, status):
    cache = HttpCache(tmp_path / "c.sqlite3")
    k = key(f"{CL}/clusters/1/")
    assert cache.put(k, httpx.Response(status, content=b"{}"), timedelta(days=1)) is False
    assert cache.get(k) is None


def test_404_is_not_cached(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(404, json={"detail": "x"}))
    for _ in range(2):
        with pytest.raises(SourceError):
            h.client.get_cluster(1)
    assert len(h.server.requests) == 2


# -- only validated responses are cached ----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "call", "bad"),
    [
        ("/api/rest/v4/search/", lambda c: c.search(query()), {"unexpected": True}),
        ("/api/rest/v4/search/", lambda c: c.search(query()), {"count": 1}),  # no `results`
        ("/api/rest/v4/clusters/1/", lambda c: c.get_cluster(1), {"detail": "weird"}),
        ("/api/rest/v4/clusters/1/", lambda c: c.get_cluster(1), {"id": 2}),  # wrong resource
        ("/api/rest/v4/opinions/1/", lambda c: c.get_opinion(1), {"id": 99}),
        ("/api/rest/v4/opinions/1/", lambda c: c.get_opinion(1), ["not", "an", "object"]),
    ],
)
def test_bad_200_is_not_cached_and_good_200_recovers_immediately(h, path, call, bad):
    good = {"id": 1, "results": []}
    h.server.on("GET", path, json_response(bad), json_response(good))
    with pytest.raises(SourceError):
        call(h.client)
    call(h.client)  # recovers on the very next call: no poisoned entry
    assert len(h.server.requests) == 2
    call(h.client)  # and now the good body is cached
    assert len(h.server.requests) == 2


def test_html_error_page_with_200_is_not_cached(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(200, text="<html>maintenance</html>", headers={"content-type": "text/html"}),
        json_response({"id": 1}),
    )
    with pytest.raises(SourceError):
        h.client.get_cluster(1)
    assert h.client.get_cluster(1).id == 1


def test_opinions_cited_edges_must_match_the_filter_before_caching(h):
    edge = {"citing_opinion": f"{CL}/opinions/777/", "cited_opinion": f"{CL}/opinions/5/"}
    h.server.on("GET", "/api/rest/v4/opinions-cited/", json_response({"results": [edge]}))
    with pytest.raises(SourceError, match="does not match"):
        list(h.client.opinions_cited(citing_opinion=1))
    assert h.cache.total_bytes() == 0


def test_invalid_entry_already_in_cache_is_dropped_and_refetched(h):
    k = key(f"{CL}/clusters/1/")
    h.cache.put(k, httpx.Response(200, content=b"<html>poison</html>"), timedelta(days=30))
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    assert h.client.get_cluster(1).id == 1
    assert len(h.server.requests) == 1
    assert h.client.get_cluster(1).id == 1
    assert len(h.server.requests) == 1


# -- warm cache cannot bypass the allowlist ----------------------------------------------------------


class WarmCache(HttpCache):
    """A cache that would happily serve anything for any key."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gets = 0

    def get(self, key):
        self.gets += 1
        return CachedResponse(200, "application/json", b'{"id": 1}')


@pytest.mark.parametrize(
    "url",
    [
        f"{CL}/opinions/1%2F/",
        f"{CL}/dockets/1/",
        "https://evil.example.net/api/rest/v4/clusters/1/",
        f"{CL}/clusters/1/?a=1&a=2",
    ],
)
def test_warm_cache_cannot_serve_a_url_the_transport_would_refuse(tmp_path, h, url):
    cache = WarmCache(tmp_path / "warm.sqlite3")
    gw = HttpGateway(budget=h.budget, cache=cache, transport=h.server.transport)
    with pytest.raises(DisallowedRequest):
        gw.request("GET", url, ttl=timedelta(days=1), parse=lambda r: r.json())
    assert cache.gets == 0  # validated before the cache was even consulted
    assert h.server.requests == []


# -- housekeeping: expiry and quota -------------------------------------------------------------------


def test_purge_expired(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    h.client.get_cluster(1)
    h.clock.advance(TTL_CLUSTER.total_seconds() + 1)
    assert h.cache.purge_expired() == 1
    assert h.clock() > T0


def test_reopens_cache_created_before_size_column(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE http_cache (
                key TEXT PRIMARY KEY, status INTEGER NOT NULL, content_type TEXT,
                body BLOB NOT NULL, stored_at REAL NOT NULL, expires_at REAL NOT NULL
            );
            INSERT INTO http_cache VALUES ('old', 200, NULL, X'7B7D', 0, 9999999999);
            """)
    cache = HttpCache(path, max_bytes=5)
    assert cache.total_bytes() <= 5
    assert cache.put("new", httpx.Response(200, content=b"12345"), timedelta(days=1))
    assert cache.total_bytes() == 5
    assert cache.get("old") is None
    assert HttpCache(path).get("new").body == b"12345"


def test_expired_rows_are_purged_on_every_write(tmp_path):
    clock = FakeClock()
    cache = HttpCache(tmp_path / "c.sqlite3", clock=clock)
    cache.put("a", httpx.Response(200, content=b"x" * 10), timedelta(seconds=5))
    clock.advance(10)
    cache.put("b", httpx.Response(200, content=b"y" * 7), timedelta(days=1))
    assert cache.total_bytes() == 7


def test_quota_evicts_to_fit_and_keeps_the_newest_entry(tmp_path):
    clock = FakeClock()
    cache = HttpCache(tmp_path / "c.sqlite3", clock=clock, max_bytes=100)
    for i in range(5):
        cache.put(f"k{i}", httpx.Response(200, content=b"z" * 40), timedelta(days=1 + i))
        clock.advance(1)
    assert cache.total_bytes() <= 100
    assert cache.get("k4") is not None  # newest survives
    assert cache.get("k0") is None  # earliest-expiring evicted first


def test_the_entry_just_written_is_never_evicted_for_expiring_sooner(tmp_path):
    cache = HttpCache(tmp_path / "c.sqlite3", max_bytes=100)
    cache.put("long", httpx.Response(200, content=b"a" * 60), timedelta(days=180))
    cache.put("short", httpx.Response(200, content=b"b" * 60), timedelta(days=1))
    assert cache.get("short") is not None
    assert cache.get("long") is None


def test_single_entry_larger_than_the_quota_is_not_stored(tmp_path):
    cache = HttpCache(tmp_path / "c.sqlite3", max_bytes=10)
    assert cache.put("k", httpx.Response(200, content=b"x" * 11), timedelta(days=1)) is False
    assert cache.total_bytes() == 0


def test_generous_fixture_limits_are_valid():
    assert GENEROUS.per_minute == 100
