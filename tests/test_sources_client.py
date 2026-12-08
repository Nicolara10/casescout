from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qs

import httpx
import pytest

from casescout.domain.citations import CitationKey
from casescout.sources import (
    ApiBudget,
    BudgetExhausted,
    BudgetLimits,
    CourtListenerClient,
    DisallowedRequest,
    HttpGateway,
    IngestCapability,
    InvalidTokenError,
    MissingTokenError,
    NotFound,
    Priority,
    RemoteQuery,
    SourceError,
)
from casescout.sources.budget import CL_API, CL_LOOKUP, Charge
from casescout.sources.models import LookupOutcome, OpinionType
from conftest import CL, GENEROUS, T0, TOKEN, json_response, load_fixture, paged


def terms_query(**kw):
    return RemoteQuery.from_terms(["qualified_immunity"], **kw)


SEARCH = "/api/rest/v4/search/"


def qs(request):
    return parse_qs(request.url.query.decode())


# -- auth ------------------------------------------------------------------------------------


def test_auth_header_format(h):
    h.server.on("GET", SEARCH, json_response(load_fixture("search_page2.json")))
    h.client.search(terms_query())
    assert h.server.requests[0].headers["authorization"] == f"Token {TOKEN}"


def test_missing_token_raises_only_when_a_call_is_made(make_harness):
    h = make_harness(token=None)  # constructing is fine
    with pytest.raises(MissingTokenError):
        h.client.get_cluster(1)
    with pytest.raises(MissingTokenError):
        h.client.citation_lookup([CitationKey(volume="999", reporter="F.4th", page="999")])
    assert h.server.requests == []


def test_rejected_token_message(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(401, json={"detail": "bad"}))
    with pytest.raises(SourceError, match="authentication failed") as info:
        h.client.get_cluster(1)
    assert info.value.status_code == 401
    assert len(h.server.requests) == 1  # 4xx not retried


def test_there_is_no_base_url_override(h):
    with pytest.raises(TypeError):
        CourtListenerClient.create(
            token=TOKEN, cache=None, budget=h.budget, base_url="https://evil.example.net/"
        )
    with pytest.raises(TypeError):
        CourtListenerClient(h.client._gw, token=TOKEN, base_url="https://evil.example.net/")


# -- search ----------------------------------------------------------------------------------


def test_search_params(h):
    h.server.on("GET", SEARCH, json_response(load_fixture("search_page2.json")))
    q = terms_query(courts=["ca11", "flsd"], date_range=(date(1990, 1, 2), date(2000, 12, 31)))
    h.client.search(q)
    params = qs(h.server.requests[0])
    assert params["type"] == ["o"]
    assert params["court"] == ["ca11 flsd"]
    assert params["filed_after"] == ["01/02/1990"]
    assert params["filed_before"] == ["12/31/2000"]
    assert params["q"] == ['"qualified immunity"']


def test_search_dtos_and_extra_fields_ignored(h):
    h.server.on("GET", SEARCH, json_response(load_fixture("search_page1.json")))
    hits = h.client.search(terms_query())
    assert [x.cluster_id for x in hits] == [900001, 900002]
    first = hits[0]
    assert first.case_name == "Example Plaintiff v. Example Defendant"
    assert first.date_filed == date(2001, 2, 3)
    assert first.citation == ["999 F.9th 999"]
    assert hits[1].date_filed == date(2002, 3, 4)  # full timestamp tolerated
    assert hits[1].opinions[0].type is OpinionType.UNRECOGNIZED  # fallback kept


def test_search_hit_opinion_type_slugs_map_to_the_enum(h):
    h.server.on("GET", SEARCH, json_response(load_fixture("search_page1.json")))
    first = h.client.search(terms_query())[0]
    assert [o.type for o in first.opinions] == [OpinionType.LEAD, OpinionType.DISSENT]


def test_every_upstream_search_slug_is_mapped():
    from casescout.sources.models import SEARCH_TYPE_SLUGS

    # Mirror of ``o_type_index_map`` in freelawproject/courtlistener cl/search/constants.py.
    upstream = {
        "010combined": "combined-opinion",
        "015unamimous": "unanimous-opinion",
        "020lead": "lead-opinion",
        "025plurality": "plurality-opinion",
        "030concurrence": "concurrence-opinion",
        "035concurrenceinpart": "in-part-opinion",
        "040dissent": "dissent",
        "050addendum": "addendum",
        "060remittitur": "remittitur",
        "070rehearing": "rehearing",
        "080onthemerits": "on-the-merits",
        "090onmotiontostrike": "on-motion-to-strike",
        "100trialcourt": "trial-court-document",
    }
    assert {slug: code.value for slug, code in SEARCH_TYPE_SLUGS.items()} == {
        slug: code for code, slug in upstream.items()
    }


def test_search_follows_next_cursor(h):
    h.server.on("GET", SEARCH, paged("search_page1.json", "C2"), paged("search_page2.json", None))
    hits = h.client.search(terms_query(), max_pages=5)
    assert [x.cluster_id for x in hits] == [900001, 900002, 900003]
    assert len(h.server.requests) == 2
    assert qs(h.server.requests[1])["cursor"] == ["C2"]
    assert h.server.requests[1].headers["authorization"] == f"Token {TOKEN}"
    assert hits[2].opinions[0].type is OpinionType.COMBINED


def test_search_max_pages_cap(h):
    counter = iter(range(100))

    def endless(request):  # every page links to yet another page
        return paged("search_page1.json", f"c{next(counter)}")(request)

    h.server.on("GET", SEARCH, endless)
    hits = h.client.search(terms_query(), max_pages=3)
    assert len(h.server.requests) == 3
    assert len(hits) == 6
    assert len(list(h.client.search_pages(terms_query()))) == 1  # default: a single page


def test_next_may_differ_by_page_param_too(h):
    def with_page(request):
        page = load_fixture("search_page1.json")
        p = {k: v for k, v in request.url.params.items() if k != "page"}
        page["next"] = httpx.URL(f"{CL}/search/", params={**p, "page": "2"}).__str__()
        return json_response(page)

    h.server.on("GET", SEARCH, with_page, paged("search_page2.json", None))
    assert len(h.client.search(terms_query(), max_pages=2)) == 3


def _next_of(h, make_next):
    def respond(request):
        page = load_fixture("search_page1.json")
        page["next"] = make_next(request)
        return json_response(page)

    h.server.on("GET", SEARCH, respond)
    with pytest.raises(DisallowedRequest):
        h.client.search(terms_query(), max_pages=3)
    assert len(h.server.requests) == 1  # nothing was sent to the refused URL
    assert all(r.url.host == "www.courtlistener.com" for r in h.server.requests)


def test_off_host_next_is_refused(h):
    _next_of(h, lambda r: "https://evil.example.net/api/rest/v4/search/?cursor=x")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: str(r.url.copy_merge_params({"cursor": "x", "q": "something else"})),
        lambda r: str(r.url.copy_merge_params({"cursor": "x", "extra": "1"})),
        lambda r: str(r.url.copy_merge_params({"cursor": "x", "court": "scotus"})),
        lambda r: str(r.url.copy_merge_params({"cursor": "x"})).replace("type=o&", ""),
        lambda r: str(r.url.copy_merge_params({"cursor": "x"})) + "&cursor=y",
        lambda r: f"{CL}/opinions-cited/?cursor=x&" + r.url.query.decode(),  # other endpoint
        lambda r: f"{CL}/search/?cursor=x",  # parameters dropped
        lambda r: str(r.url.copy_merge_params({"cursor": "x"})).replace("https:", "http:"),
        lambda r: str(r.url.copy_merge_params({"cursor": "x"})).replace(
            "courtlistener.com", "courtlistener.com:8443"
        ),
        lambda r: str(r.url.copy_merge_params({"cursor": "x"})).replace(
            "/v4/search/", "/v3/search/"
        ),
        lambda r: "https://api.govinfo.gov/packages/x",
    ],
)
def test_next_must_keep_origin_endpoint_and_original_params(h, mutate):
    _next_of(h, mutate)


def test_next_off_host_never_carries_the_token(h):
    page = load_fixture("search_page1.json")
    page["next"] = "https://evil.example.net/api/rest/v4/search/?cursor=x"
    h.server.on("GET", SEARCH, json_response(page))
    with pytest.raises(DisallowedRequest):
        h.client.search(terms_query(), max_pages=2)
    assert [r.url.host for r in h.server.requests] == ["www.courtlistener.com"]


@pytest.mark.parametrize("raw", ["qualified immunity", b"x", None, 5])
def test_search_rejects_non_remote_query(h, raw):
    with pytest.raises(TypeError):
        h.client.search(raw)
    with pytest.raises(TypeError):
        h.client.search_pages(raw)
    assert h.server.requests == []


def test_max_pages_must_be_positive(h):
    with pytest.raises(ValueError):
        h.client.search(terms_query(), max_pages=0)


def test_operator_seed_queries_require_ingest_priority(h):
    q = RemoteQuery.from_operator_seed(IngestCapability.issue(), "example seed")
    with pytest.raises(DisallowedRequest, match="ingest-priority"):
        h.client.search(q)
    assert h.server.requests == []


# -- clusters, opinions, opinions-cited --------------------------------------------------------


def test_get_cluster(h):
    h.server.on("GET", "/api/rest/v4/clusters/900001/", json_response(load_fixture("cluster.json")))
    c = h.client.get_cluster(900001)
    assert c.case_name == "Example Plaintiff v. Example Defendant"
    assert c.date_filed == date(2001, 2, 3)
    assert c.citations[0].reporter == "F.9th"
    assert c.sub_opinion_ids == [910001, 910002]


@pytest.mark.parametrize("bad", [0, -1, "1", 1.5, True, None])
def test_ids_must_be_positive_ints(h, bad):
    with pytest.raises(ValueError):
        h.client.get_cluster(bad)
    with pytest.raises(ValueError):
        h.client.get_opinion(bad)
    assert h.server.requests == []


def test_get_opinion_trims_fields_by_default(h):
    h.server.on("GET", "/api/rest/v4/opinions/910001/", json_response(load_fixture("opinion.json")))
    op = h.client.get_opinion(910001)
    fields = qs(h.server.requests[0])["fields"][0].split(",")
    assert "html_with_citations" in fields
    assert "plain_text" not in fields
    assert op.type is OpinionType.LEAD  # detail codes unchanged
    assert op.cluster_id == 900001
    assert "Synthetic opinion text" in op.html_with_citations


def test_get_opinion_custom_fields_and_cluster_id_from_url(h):
    h.server.on(
        "GET",
        "/api/rest/v4/opinions/5/",
        json_response({"id": 5, "cluster": f"{CL}/clusters/77/", "type": "015unamimous"}),
    )
    op = h.client.get_opinion(5, fields=["cluster", "type", "id"])
    assert qs(h.server.requests[0])["fields"] == ["cluster,type,id"]
    assert op.cluster_id == 77
    assert op.type is OpinionType.UNANIMOUS


@pytest.mark.parametrize(
    "fields",
    [
        ["id", "evil_field"],
        ["id,plain_text"],
        ["id", "type&x=1"],
        ["*"],
        [],
        ["../x"],
    ],
)
def test_get_opinion_rejects_fields_outside_the_enumerated_set(h, fields):
    with pytest.raises(ValueError):
        h.client.get_opinion(5, fields=fields)
    assert h.server.requests == []


def test_no_batch_fetch_is_ever_attempted(h):
    h.server.on("GET", "/api/rest/v4/opinions/1/", json_response({"id": 1}))
    h.client.get_opinion(1)
    assert "id__in" not in str(h.server.requests[0].url)


def test_opinion_type_detail_codes_are_unchanged():
    assert {t.value for t in OpinionType if t is not OpinionType.UNRECOGNIZED} == {
        "010combined",
        "015unamimous",
        "020lead",
        "025plurality",
        "030concurrence",
        "035concurrenceinpart",
        "040dissent",
        "050addendum",
        "060remittitur",
        "070rehearing",
        "080onthemerits",
        "090onmotiontostrike",
        "100trialcourt",
    }


def test_opinions_cited_pages_and_edges(h):
    def page1(request):
        page = load_fixture("opinions_cited_page1.json")
        page["next"] = f"{CL}/opinions-cited/?citing_opinion=910001&cursor=C2"
        return json_response(page)

    h.server.on(
        "GET",
        "/api/rest/v4/opinions-cited/",
        page1,
        json_response(load_fixture("opinions_cited_page2.json")),
    )
    edges = list(h.client.opinions_cited(citing_opinion=910001))
    assert [e.cited_opinion_id for e in edges] == [920001, 920002, 920003]
    assert {e.citing_opinion_id for e in edges} == {910001}
    assert qs(h.server.requests[0])["citing_opinion"] == ["910001"]
    assert len(h.server.requests) == 2


def test_opinions_cited_by_cited_opinion_and_max_pages(h):
    def edges(request):
        n = len(h.server.requests)
        page = {
            "next": f"{CL}/opinions-cited/?cited_opinion=920001&cursor=c{n}",
            "results": [
                {
                    "citing_opinion": f"{CL}/opinions/{n}/",
                    "cited_opinion": f"{CL}/opinions/920001/",
                }
            ],
        }
        return json_response(page)

    h.server.on("GET", "/api/rest/v4/opinions-cited/", edges)
    got = list(h.client.opinions_cited(cited_opinion=920001, max_pages=2))
    assert len(h.server.requests) == 2 and len(got) == 2
    assert qs(h.server.requests[0])["cited_opinion"] == ["920001"]


def test_opinions_cited_needs_a_filter(h):
    with pytest.raises(ValueError):
        list(h.client.opinions_cited())


def test_bad_shape_raises_source_error(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"no_id": True}))
    with pytest.raises(SourceError, match="unexpected response shape"):
        h.client.get_cluster(1)


# -- errors and retries ------------------------------------------------------------------------


def test_404_is_not_found_and_not_retried(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(404, json={"detail": "nope"}))
    with pytest.raises(NotFound):
        h.client.get_cluster(1)
    assert len(h.server.requests) == 1


def test_400_not_retried(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(400, json={"detail": "bad"}))
    with pytest.raises(SourceError) as info:
        h.client.get_cluster(1)
    assert info.value.status_code == 400
    assert len(h.server.requests) == 1
    assert h.clock.sleeps == []


def test_retry_on_503_then_success(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(503),
        httpx.Response(502),
        json_response({"id": 1}),
    )
    assert h.client.get_cluster(1).id == 1
    assert len(h.server.requests) == 3
    assert len(h.clock.sleeps) == 2  # exponential backoff with jitter (injected sleep)
    assert all(s > 0 for s in h.clock.sleeps)


def test_retries_stop_at_four_attempts(make_harness):
    h = make_harness(GENEROUS, Priority.INGEST)
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(504))
    with pytest.raises(SourceError) as info:
        h.client.get_cluster(1)
    assert info.value.status_code == 504
    assert len(h.server.requests) == 4


@pytest.mark.parametrize("exc", [httpx.ConnectTimeout("t"), httpx.ConnectError("c")])
def test_retry_on_timeouts_and_connection_errors(h, exc):
    h.server.on("GET", "/api/rest/v4/clusters/1/", exc, json_response({"id": 1}))
    assert h.client.get_cluster(1).id == 1
    assert len(h.server.requests) == 2


def test_every_attempt_spends_budget(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(503), json_response({"id": 1}))
    h.client.get_cluster(1)
    assert h.budget.remaining()["minute"] == 98


def test_429_honors_retry_after_and_counts_against_budget(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(
            429, json={"detail": "Request was throttled."}, headers={"Retry-After": "7"}
        ),
        json_response({"id": 1}),
    )
    assert h.client.get_cluster(1).id == 1
    assert h.clock.sleeps == [7.0]
    assert h.budget.remaining()["minute"] == 98  # both attempts counted


def test_429_with_long_retry_after_raises_budget_exhausted_for_queries(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(429, json={"detail": "throttled"}, headers={"Retry-After": "3000"}),
    )
    with pytest.raises(BudgetExhausted) as info:
        h.client.get_cluster(1)
    assert info.value.retry_after == 3000
    assert h.clock.sleeps == []
    assert len(h.server.requests) == 1


def test_429_long_retry_after_is_waited_out_by_ingest(make_harness):
    h = make_harness(GENEROUS, Priority.INGEST)
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(429, headers={"Retry-After": "300"}),
        json_response({"id": 1}),
    )
    assert h.client.get_cluster(1).id == 1
    assert h.clock.sleeps == [300.0]


def test_local_budget_exhaustion_makes_no_request(make_harness):
    h = make_harness(BudgetLimits(per_minute=1, per_hour=50, per_day=125))
    h.server.on("GET", "/api/rest/v4/clusters/1/", json_response({"id": 1}))
    h.server.on("GET", "/api/rest/v4/clusters/2/", json_response({"id": 2}))
    h.client.get_cluster(1)
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(2)  # needs a 60s wait > 15s
    assert len(h.server.requests) == 1


# -- one wait deadline per logical call -----------------------------------------------------------------


def test_backoff_sleeps_share_the_query_deadline(make_harness):
    h = make_harness(
        BudgetLimits(
            per_minute=100, per_hour=1000, per_day=10_000, query_reserve=0, query_max_wait=2.5
        )
    )
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(503))
    with pytest.raises(BudgetExhausted) as info:
        h.client.get_cluster(1)
    assert info.value.window == "deadline"
    assert sum(h.clock.sleeps) <= 2.5  # without a shared deadline: 1+2+4 = 7+ s


def test_retry_after_and_backoff_share_one_deadline(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(429, headers={"Retry-After": "14"}),
        httpx.Response(503),
        json_response({"id": 1}),
    )
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(1)  # 14 s + >=2 s backoff > 15 s
    assert sum(h.clock.sleeps) <= 15


def test_budget_wait_and_backoff_share_one_deadline(make_harness):
    h = make_harness(BudgetLimits(per_minute=1, per_hour=100, per_day=1000, query_reserve=0))
    h.server.on("GET", "/api/rest/v4/clusters/1/", httpx.Response(503), json_response({"id": 1}))
    h.budget.acquire([Charge(CL_API, 1)], Priority.QUERY)
    h.clock.advance(50)  # a slot frees in 10 s: fits
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(1)  # 10 s budget wait + backoff for the 503 + another 60 s wait
    assert sum(h.clock.sleeps) <= 15


def test_server_cooldown_is_persisted_for_other_processes(h, tmp_path):
    h.server.on(
        "GET", "/api/rest/v4/clusters/1/", httpx.Response(429, headers={"Retry-After": "3000"})
    )
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(1)
    other = ApiBudget(tmp_path / "budget.sqlite3", clock=h.clock, sleep=h.clock.sleep)
    with pytest.raises(BudgetExhausted) as info:
        other.acquire([Charge(CL_API, 1)], Priority.QUERY)
    assert info.value.window == "cooldown"
    assert info.value.retry_after == pytest.approx(3000)


def test_short_server_cooldown_expires(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(429, headers={"Retry-After": "5"}),
        json_response({"id": 1}),
    )
    h.client.get_cluster(1)  # waited 5 s once; the cooldown did not add a second wait
    assert h.clock.sleeps == [5.0]


# -- budget enforcement ----------------------------------------------------------------------------------


def test_budget_is_required(tmp_path):
    with pytest.raises(TypeError):
        HttpGateway(budget=None)
    with pytest.raises(TypeError):
        CourtListenerClient.create(token=TOKEN, cache=None, budget=None)
    with pytest.raises(TypeError):
        CourtListenerClient("not a gateway", token=TOKEN)


def test_priority_is_fixed_at_construction(make_harness):
    h = make_harness(priority=Priority.INGEST)
    assert h.client._gw.priority is Priority.INGEST
    with pytest.raises(AttributeError):
        h.client._gw.priority = Priority.QUERY
    with pytest.raises(TypeError):
        h.client.get_cluster(1, priority=Priority.QUERY)


def test_gateway_coerces_string_priority_and_rejects_invalid_priority(h):
    gateway = HttpGateway(budget=h.budget, priority="ingest", transport=h.server.transport)
    try:
        assert gateway.priority is Priority.INGEST
    finally:
        gateway.close()
    with pytest.raises(ValueError):
        HttpGateway(budget=h.budget, priority="invalid", transport=h.server.transport)


def test_bucket_and_cost_are_not_caller_selectable(h):
    with pytest.raises(TypeError):
        h.client._gw.request("GET", f"{CL}/clusters/1/", parse=lambda r: r, bucket="cl_api", cost=0)


def test_charges_are_derived_from_the_request():
    from casescout.sources.allowlist import canonical_target

    ordinary = httpx.Request("GET", f"{CL}/clusters/1/")
    assert HttpGateway._charges(ordinary, canonical_target(ordinary)) == [Charge(CL_API, 1)]
    lookup = httpx.Request(
        "POST", f"{CL}/citation-lookup/", data={"text": "1 F.4th 1\n2 F.4th 2\n"}
    )
    assert HttpGateway._charges(lookup, canonical_target(lookup)) == [
        Charge(CL_API, 1),
        Charge(CL_LOOKUP, 2),
    ]


def test_redirect_hops_each_cost_a_request(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(301, headers={"location": f"{CL}/clusters/2/"}),
    )
    h.server.on("GET", "/api/rest/v4/clusters/2/", json_response({"id": 2}))
    assert h.client.get_cluster(1).id == 2
    assert h.server.paths() == ["/api/rest/v4/clusters/1/", "/api/rest/v4/clusters/2/"]
    assert h.budget.remaining()["minute"] == 98  # two requests spent
    # The requested ID is a persistent cache alias, including across client restarts.
    client = CourtListenerClient.create(
        token=TOKEN, cache=h.cache, budget=h.budget, transport=h.server.transport
    )
    try:
        assert client.get_cluster(1).id == 2
    finally:
        client.close()
    assert len(h.server.requests) == 2 and h.budget.remaining()["minute"] == 98


def test_cluster_redirect_rejects_body_that_matches_only_original_id(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(
            301,
            headers={
                "location": f"{CL}/clusters/2/",
            },
        ),
    )
    h.server.on("GET", "/api/rest/v4/clusters/2/", json_response({"id": 1}))
    with pytest.raises(SourceError, match="final URL"):
        h.client.get_cluster(1)
    assert h.cache.total_bytes() == 0


def test_refused_redirect_hop_spends_nothing_and_is_never_sent(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(302, headers={"location": "https://evil.example.net/steal"}),
    )
    h.server.on("GET", "/steal", json_response({"leak": True}))
    with pytest.raises(DisallowedRequest):
        h.client.get_cluster(1)
    assert h.server.paths() == ["/api/rest/v4/clusters/1/"]  # nothing reached the destination
    assert h.budget.remaining()["minute"] == 99  # only the first, legitimate request


def test_redirect_to_ambiguous_path_on_allowed_host_is_refused(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(302, headers={"location": f"{CL}/clusters/1%2F../"}),
    )
    with pytest.raises(DisallowedRequest):
        h.client.get_cluster(1)
    assert len(h.server.requests) == 1


def test_redirect_loop_is_bounded(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(302, headers={"location": f"{CL}/clusters/1/"}),
    )
    with pytest.raises(SourceError, match="too many redirects"):
        h.client.get_cluster(1)
    assert len(h.server.requests) == 6  # initial + 5 hops


def test_redirect_to_another_allowed_origin_is_refused(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(302, headers={"location": "https://www.govinfo.gov/link/uscode/42/1983"}),
    )
    h.server.on("GET", "/link/uscode/42/1983", json_response({"id": 1}))
    with pytest.raises(DisallowedRequest):
        h.client.get_cluster(1)
    assert h.server.requests[0].headers["authorization"] == f"Token {TOKEN}"
    assert h.server.paths() == ["/api/rest/v4/clusters/1/"]
    assert h.budget.remaining()["minute"] == 99  # the govinfo hop is not a CourtListener call


def test_id_only_get_cannot_redirect_into_search(h):
    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        httpx.Response(302, headers={"location": f"{CL}/search/"}),
    )
    h.server.on("GET", SEARCH, json_response({"results": []}))
    with pytest.raises(DisallowedRequest):
        h.client.get_cluster(1)
    assert h.server.paths() == ["/api/rest/v4/clusters/1/"]


def test_opinion_detail_cannot_redirect_into_search(h):
    opinion_path = "/api/rest/v4/opinions/1/"
    h.server.on("GET", opinion_path, httpx.Response(302, headers={"location": SEARCH}))
    h.server.on("GET", SEARCH, json_response({"id": 1}))
    with pytest.raises(DisallowedRequest, match="outside the original operation"):
        h.client.get_opinion(1)
    assert h.server.paths() == [opinion_path]


def test_search_redirect_cannot_replace_the_validated_query(h):
    h.server.on(
        "GET",
        SEARCH,
        httpx.Response(302, headers={"location": f"{CL}/search/?q=seed"}),
    )
    with pytest.raises(DisallowedRequest):
        h.client.search(terms_query())
    assert len(h.server.requests) == 1


# -- citation lookup ---------------------------------------------------------------------------


def keys(n):
    return [CitationKey(volume=str(i), reporter="F.4th", page=str(i)) for i in range(1, n + 1)]


LOOKUP = "/api/rest/v4/citation-lookup/"


@pytest.mark.parametrize(
    "destination", ["https://api.govinfo.gov/search", f"{CL}/citation-lookup/"]
)
def test_citation_post_never_follows_redirect(h, destination):
    h.server.on("POST", LOOKUP, httpx.Response(307, headers={"location": destination}))
    h.server.on("POST", "/search", json_response([]))
    with pytest.raises(DisallowedRequest):
        h.client.citation_lookup(keys(1))
    assert h.server.paths() == [LOOKUP]


def test_lookup_status_mapping(h):
    h.server.on("POST", LOOKUP, json_response(load_fixture("citation_lookup.json")))
    resp = h.client.citation_lookup(keys(5))
    assert [r.status for r in resp.results] == [200, 300, 400, 404, 429]
    assert [r.outcome for r in resp.results] == [
        LookupOutcome.FOUND,
        LookupOutcome.AMBIGUOUS,
        LookupOutcome.INVALID,
        LookupOutcome.NOT_FOUND,
        LookupOutcome.UNCHECKED,
    ]
    assert resp.results[0].clusters[0].id == 900001
    assert len(resp.results[1].clusters) == 2
    req = h.server.requests[0]
    assert req.headers["content-type"].startswith("application/x-www-form-urlencoded")
    assert parse_qs(req.content.decode())["text"][0].splitlines()[0] == "1 F.4th 1"


def test_lookup_per_citation_429_is_unchecked_and_incomplete(h):
    h.server.on("POST", LOOKUP, json_response(load_fixture("citation_lookup.json")))
    resp = h.client.citation_lookup(keys(5))
    assert resp.complete is False
    assert resp.unchecked_keys == [keys(5)[4]]  # "5 F.4th 5" was throttled
    assert resp.rate_limited_until is None  # the server gave no time: none invented


def test_lookup_keys_missing_from_results_are_unchecked(h):
    h.server.on("POST", LOOKUP, json_response(load_fixture("citation_lookup.json")[:2]))
    resp = h.client.citation_lookup(keys(4))
    assert resp.unchecked_keys == keys(4)[2:]
    assert not resp.complete


def test_lookup_fully_answered_batch_is_complete(h):
    h.server.on("POST", LOOKUP, json_response(load_fixture("citation_lookup.json")[:4]))
    resp = h.client.citation_lookup(keys(4))
    assert resp.complete and resp.unchecked_keys == []


def test_partial_lookup_is_refetched_then_the_complete_result_is_cached(h):
    rows = load_fixture("citation_lookup.json")[:2]
    h.server.on("POST", LOOKUP, json_response(rows[:1]), json_response(rows))
    assert h.client.citation_lookup(keys(2)).unchecked_keys == keys(2)[1:]
    assert h.cache.total_bytes() == 0
    assert h.client.citation_lookup(keys(2)).complete
    assert h.client.citation_lookup(keys(2)).complete
    assert h.server.paths() == [LOOKUP, LOOKUP]


def test_lookup_refetches_partial_results_already_in_the_cache(h):
    request = httpx.Request("POST", f"{CL}/citation-lookup/", data={"text": str(keys(1)[0])})
    rows = load_fixture("citation_lookup.json")[:1]
    h.cache.put(h.cache.key_for(request), json_response([]), timedelta(days=1))
    h.server.on("POST", LOOKUP, json_response(rows))
    assert h.client.citation_lookup(keys(1)).complete
    assert h.server.paths() == [LOOKUP]


def test_lookup_unknown_status_is_unchecked_and_not_cached(h):
    rows = load_fixture("citation_lookup.json")[:1]
    h.server.on("POST", LOOKUP, json_response([{**rows[0], "status": 418}]), json_response(rows))
    first = h.client.citation_lookup(keys(1))
    assert first.results[0].outcome is LookupOutcome.UNCHECKED
    assert first.unchecked_keys == keys(1)
    assert h.cache.total_bytes() == 0
    assert h.client.citation_lookup(keys(1)).complete
    assert h.server.paths() == [LOOKUP, LOOKUP]


def test_lookup_alias_without_matching_citation_is_unchecked_and_not_cached(h):
    row = load_fixture("citation_lookup.json")[0]
    alias_only = {**row, "citation": "2 F.4th 2", "normalized_citations": ["1 F.4th 1"]}
    h.server.on(
        "POST",
        LOOKUP,
        json_response([alias_only]),
        json_response([{**row, "citation": "1 f4th 1"}]),
    )
    batch = keys(1)
    result = h.client.citation_lookup(batch)
    assert result.unchecked_keys == batch and not result.complete
    assert h.cache.total_bytes() == 0
    assert h.client.citation_lookup(batch).complete
    assert h.server.paths() == [LOOKUP, LOOKUP]


@pytest.mark.parametrize("problem", ["duplicate", "extra", "cluster count", "conflicting aliases"])
def test_lookup_does_not_cache_inconsistent_results(h, problem):
    rows = load_fixture("citation_lookup.json")[:1]
    row = rows[0]
    bad = {
        "duplicate": [row, row],
        "extra": [row, {**row, "citation": "2 F.4th 2", "normalized_citations": []}],
        "cluster count": [{**row, "clusters": []}],
        "conflicting aliases": [{**row, "normalized_citations": ["2 F.4th 2"]}],
    }[problem]
    count = 2 if problem == "conflicting aliases" else 1
    h.server.on("POST", LOOKUP, json_response(bad))
    result = h.client.citation_lookup(keys(count))
    assert len(result.results) == len(bad)
    assert h.cache.total_bytes() == 0
    assert result.unchecked_keys == ([] if problem == "extra" else keys(count))


def test_lookup_chunks_at_250(make_harness):
    h = make_harness(GENEROUS, Priority.INGEST)
    h.server.on("POST", LOOKUP, json_response([]))
    resp = h.client.citation_lookup(keys(251))  # 2 chunks: 250 + 1
    sizes = [len(parse_qs(r.content.decode())["text"][0].splitlines()) for r in h.server.requests]
    assert sizes == [250, 1]
    assert len(resp.unchecked_keys) == 251  # the empty bodies answered nothing


def test_lookup_chunk_size_is_capped_by_citations_per_minute(make_harness):
    h = make_harness(
        BudgetLimits(
            per_minute=100, per_hour=1000, per_day=10_000, query_reserve=0, lookup_per_minute=100
        ),
        Priority.INGEST,
    )
    h.server.on("POST", LOOKUP, json_response([]))
    h.client.citation_lookup(keys(251))
    sizes = [len(parse_qs(r.content.decode())["text"][0].splitlines()) for r in h.server.requests]
    assert sizes == [100, 100, 51]


def test_lookup_exactly_250_is_one_request(h):
    h.server.on("POST", LOOKUP, json_response([]))
    h.client.citation_lookup(keys(250))
    assert len(h.server.requests) == 1


def test_lookup_empty_keys_makes_no_request(h):
    assert h.client.citation_lookup([]).results == []
    assert h.server.requests == []


def test_lookup_duplicate_keys_are_sent_once(h):
    h.server.on("POST", LOOKUP, json_response([]))
    h.client.citation_lookup(keys(1) * 3)
    assert parse_qs(h.server.requests[0].content.decode())["text"][0] == "1 F.4th 1"


@pytest.mark.parametrize("field", ["wait_until", "wait_util"])
def test_lookup_http_429_surfaces_wait_until(h, field):
    until = datetime.fromtimestamp(T0 + 3600, UTC)
    h.server.on(
        "POST",
        LOOKUP,
        httpx.Response(
            429,
            json={"error_message": "throttled", field: until.isoformat().replace("+00:00", "Z")},
        ),
    )
    resp = h.client.citation_lookup(keys(3))
    assert resp.rate_limited_until == until
    assert resp.complete is False and resp.results == []
    assert resp.unchecked_keys == keys(3)
    assert len(h.server.requests) == 1
    assert h.clock.sleeps == []


def test_lookup_http_429_without_a_time_invents_none(h):
    h.server.on("POST", LOOKUP, httpx.Response(429, json={"error_message": "slow down"}))
    resp = h.client.citation_lookup(keys(1))
    assert resp.rate_limited_until is None
    assert resp.unchecked_keys == keys(1)


def test_lookup_short_429_wait_is_retried(h):
    until = datetime.fromtimestamp(T0 + 5, UTC).isoformat()
    h.server.on(
        "POST",
        LOOKUP,
        httpx.Response(429, json={"error_message": "x", "wait_until": until}),
        json_response(load_fixture("citation_lookup.json")[:1]),
    )
    resp = h.client.citation_lookup(keys(1))
    assert resp.complete
    assert h.clock.sleeps == [5.0]


@pytest.mark.parametrize(
    ("body", "blocked"),
    [
        ({"detail": "Request was throttled."}, {CL_API}),
        ({"wait_until": "unparseable"}, {CL_LOOKUP}),
        ({"wait_util": "unparseable"}, {CL_LOOKUP}),
        ({"error_message": "Exceeded the allowed rate."}, {CL_LOOKUP}),
        ({"error_message": "Slow down."}, {CL_API, CL_LOOKUP}),
    ],
)
def test_lookup_http_429_persists_cooldown_in_the_correct_buckets(h, tmp_path, body, blocked):
    h.server.on("POST", LOOKUP, json_response(body, 429, {"Retry-After": "300"}))
    assert not h.client.citation_lookup(keys(1)).complete
    other = ApiBudget(tmp_path / "budget.sqlite3", GENEROUS, clock=h.clock, monotonic=h.clock)
    for bucket in (CL_API, CL_LOOKUP):
        if bucket in blocked:
            with pytest.raises(BudgetExhausted) as info:
                other.acquire([Charge(bucket, 1)])
            assert info.value.window == "cooldown" and info.value.retry_after == 300
        else:
            assert other.acquire([Charge(bucket, 1)])
    assert h.server.paths() == [LOOKUP]


def test_lookup_second_chunk_throttled_returns_partial(make_harness):
    h = make_harness(GENEROUS, Priority.INGEST)
    until = datetime.fromtimestamp(T0 + 5000, UTC)
    first = [
        {"citation": str(k), "normalized_citations": [str(k)], "status": 404, "clusters": []}
        for k in keys(250)
    ]
    h.server.on(
        "POST",
        LOOKUP,
        json_response(first),
        httpx.Response(429, json={"error_message": "x", "wait_until": until.isoformat()}),
    )
    resp = h.client.citation_lookup(keys(251))
    assert len(resp.results) == 250 and not resp.complete
    assert resp.unchecked_keys == keys(251)[250:]
    assert resp.rate_limited_until == until


def test_lookup_query_priority_stops_when_lookup_bucket_is_full(make_harness):
    h = make_harness(BudgetLimits(per_minute=100, per_hour=1000, per_day=10_000, query_reserve=0))
    h.server.on("POST", LOOKUP, json_response([]))
    resp = h.client.citation_lookup(keys(100))  # chunks of 60 (citations/minute) then 40
    assert len(h.server.requests) == 1  # the second chunk would need a 60 s wait > 15 s
    assert not resp.complete and resp.rate_limited_until is not None
    assert len(resp.unchecked_keys) == 100


def test_lookup_charges_both_buckets_per_network_attempt(h):
    h.server.on("POST", LOOKUP, httpx.Response(503), json_response([]))
    h.client.citation_lookup(keys(40))
    assert len(h.server.requests) == 2
    assert h.budget.remaining()["minute"] == 98  # 1 ordinary request per attempt
    assert h.budget.remaining(CL_LOOKUP)["minute"] == 1000 - 80  # 40 citations per attempt


def test_lookup_results_with_throttled_citations_are_not_cached(h):
    h.server.on("POST", LOOKUP, json_response(load_fixture("citation_lookup.json")))
    h.client.citation_lookup(keys(5))
    h.client.citation_lookup(keys(5))
    assert len(h.server.requests) == 2  # contains a 429 entry: stale, must not be cached


def test_lookup_clean_results_are_cached(h):
    h.server.on("POST", LOOKUP, json_response(load_fixture("citation_lookup.json")[:2]))
    h.client.citation_lookup(keys(2))
    h.client.citation_lookup(keys(2))
    assert len(h.server.requests) == 1
    h.client.citation_lookup(keys(3))  # different payload: different key
    assert len(h.server.requests) == 2


def test_lookup_bad_shape_is_not_cached(h):
    h.server.on("POST", LOOKUP, json_response({"detail": "oops"}), json_response([]))
    with pytest.raises(SourceError):
        h.client.citation_lookup(keys(1))
    h.client.citation_lookup(keys(1))
    assert len(h.server.requests) == 2


# -- citation lookup input (H7): only well-formed CitationKey ever leaves -----------------------------


@pytest.mark.parametrize(
    "bad",
    [
        ["my client John Doe sued Acme Corp"],
        ["1 F.4th 1"],
        "1 F.4th 1",
        b"1 F.4th 1",
        [("1", "F.4th", "1")],
        [{"volume": "1", "reporter": "F.4th", "page": "1"}],
        [None],
        None,
        42,
    ],
)
def test_lookup_rejects_non_citation_key_input_with_zero_calls(h, bad):
    with pytest.raises(TypeError):
        h.client.citation_lookup(bad)
    assert h.server.requests == []


def test_lookup_validates_the_whole_batch_before_the_first_request(h):
    batch = [*keys(300), "client secret text"]  # the bad item would be in the second chunk
    with pytest.raises(TypeError):
        h.client.citation_lookup(batch)
    assert h.server.requests == []


def test_lookup_revalidates_keys_built_without_validation(h):
    forged = CitationKey.model_construct(volume="1", reporter="client John Doe v. Acme", page="2")
    with pytest.raises(ValueError):
        h.client.citation_lookup([forged])
    assert h.server.requests == []


def test_lookup_batch_size_is_capped(h):
    with pytest.raises(ValueError):
        h.client.citation_lookup(keys(1) * 5001)
    assert h.server.requests == []


# -- credentials -----------------------------------------------------------------------------------------


def test_malformed_token_is_rejected_before_any_request(make_harness):
    h = make_harness(token="bad token!")
    with pytest.raises(InvalidTokenError):
        h.client.get_cluster(1)
    assert h.server.requests == []


# -- factory ---------------------------------------------------------------------------------------


def test_factory_builds_client_from_settings(monkeypatch, tmp_path):
    from casescout.config import Settings
    from casescout.sources.factory import build_courtlistener_client

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COURTLISTENER_API_TOKEN", TOKEN)
    monkeypatch.setenv("CASESCOUT_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CASESCOUT_CL_PER_MINUTE", "2")
    settings = Settings()
    assert settings.remote_search_enabled is False
    client = build_courtlistener_client(settings, priority="query", transport=_ok_transport())
    assert (tmp_path / "d" / "http_cache.sqlite3").exists()
    assert (tmp_path / "d" / "api_budget.sqlite3").exists()
    assert client._gw.budget.limits.per_minute == 2
    assert client._gw.priority is Priority.QUERY
    assert client.get_cluster(1).id == 1


def test_factory_validates_priority_before_touching_disk(tmp_path):
    from casescout.config import Settings
    from casescout.sources.factory import build_courtlistener_client

    data_dir = tmp_path / "data"
    with pytest.raises(ValueError):
        build_courtlistener_client(Settings(data_dir=data_dir), priority="invalid")
    assert not data_dir.exists()


def test_settings_reject_unusable_budget_numbers(monkeypatch, tmp_path):
    from pydantic import ValidationError

    from casescout.config import Settings

    monkeypatch.chdir(tmp_path)
    for var, value in [
        ("CASESCOUT_CL_PER_MINUTE", "0"),
        ("CASESCOUT_CL_LOOKUP_PER_MINUTE", "0"),
        ("CASESCOUT_CL_QUERY_RESERVE", "125"),
        ("CASESCOUT_CL_QUERY_RESERVE", "-1"),
    ]:
        monkeypatch.setenv(var, value)
        with pytest.raises(ValidationError):
            Settings()
        monkeypatch.delenv(var)


def _ok_transport():
    return httpx.MockTransport(lambda request: httpx.Response(200, json={"id": 1}))
