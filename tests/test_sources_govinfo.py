"""govinfo client (Step 3): link-service path, API fallback, allowlist, key handling, budget."""

from __future__ import annotations

import dataclasses
import gzip
import json
import logging
import time
import traceback
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from casescout.config import Settings
from casescout.domain.citations import CitationKey
from casescout.sources import (
    ApiBudget,
    BudgetExhausted,
    BudgetLimits,
    DisallowedRequest,
    DiscoveryInconclusive,
    GovinfoClient,
    HttpCache,
    InvalidApiKeyError,
    MissingApiKeyError,
    Priority,
    SourceError,
)
from casescout.sources.allowlist import canonical_target
from casescout.sources.budget import CL_API, CL_LOOKUP, GOVINFO_API, GOVINFO_WWW, Charge
from casescout.sources.factory import build_govinfo_client
from casescout.sources.govinfo import html_to_text, parse_usc_section
from casescout.sources.http import Credential, _check_govinfo_redirect
from casescout.sources.models import UscSection
from conftest import CL, T0, FakeClock, FakeServer, json_response

FIXTURES = Path(__file__).parent / "fixtures" / "govinfo"
KEY = "SYNTHETICGOVINFOKEY00000000000000000000"
WWW = "https://www.govinfo.gov"
API = "https://api.govinfo.gov"
LINK = WWW + "/link/uscode"
LAST_MODIFIED = "Thu, 12 Mar 2026 03:38:23 GMT"
GENEROUS = BudgetLimits(govinfo_per_hour=1000, govinfo_www_per_minute=1000)

CONTENT_1983 = (
    "/content/pkg/USCODE-2024-title42/html/USCODE-2024-title42-chap21-subchapI-sec1983.htm"
)
GRANULE_1983 = "USCODE-2024-title42-chap21-subchapI-sec1983"
PKG_2024 = "USCODE-2024-title42"

CASES = {
    (42, "1983"): ("usc_42_1983.html", CONTENT_1983),
    (28, "1331"): (
        "usc_28_1331.html",
        "/content/pkg/USCODE-2024-title28/html/USCODE-2024-title28-partIV-chap85-sec1331.htm",
    ),
    (15, "78j-1"): (
        "usc_15_78j-1.html",
        "/content/pkg/USCODE-2024-title15/html/USCODE-2024-title15-chap2B-sec78j-1.htm",
    ),
}


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def html_response(body: bytes, **headers: str) -> httpx.Response:
    return httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/html", "last-modified": LAST_MODIFIED, **headers},
    )


def redirect(location: str) -> httpx.Response:
    return httpx.Response(302, headers={"location": location})


class Harness:
    def __init__(self, tmp_path, limits: BudgetLimits, key: str | None, priority: Priority):
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.clock = FakeClock()
        self.server = FakeServer()
        self.cache = HttpCache(tmp_path / "cache.sqlite3", clock=self.clock)
        self.budget = ApiBudget(
            tmp_path / "budget.sqlite3",
            limits,
            clock=self.clock,
            sleep=self.clock.sleep,
            monotonic=self.clock,
        )
        self.client = GovinfoClient.create(
            api_key=key,
            cache=self.cache,
            budget=self.budget,
            priority=priority,
            transport=self.server.transport,
            clock=self.clock,
            sleep=self.clock.sleep,
        )
        self.client._today = lambda: date(2026, 12, 8)

    def serve_link(self, title: int, section: str, *, link_headers: dict | None = None) -> None:
        name, content_path = CASES[(title, section)]
        self.server.on("GET", f"/link/uscode/{title}/{section}", redirect(WWW + content_path))
        self.server.on("GET", content_path, html_response(fixture(name)))

    def hosts(self) -> list[str]:
        return [r.url.host for r in self.server.requests]

    def api_requests(self) -> list[httpx.Request]:
        return [r for r in self.server.requests if r.url.host == "api.govinfo.gov"]

    def www_requests(self) -> list[httpx.Request]:
        return [r for r in self.server.requests if r.url.host == "www.govinfo.gov"]


@pytest.fixture
def make_gov(tmp_path):
    count = 0

    def factory(limits=GENEROUS, key: str | None = None, priority=Priority.QUERY) -> Harness:
        nonlocal count
        count += 1  # every harness gets its own cache and budget files
        return Harness(tmp_path / f"h{count}", limits, key, priority)

    return factory


@pytest.fixture
def g(make_gov) -> Harness:
    return make_gov()


def serve_api_fallback(h: Harness, *, link_status: int = 500) -> None:
    """Link service down; API: 2026 and 2025 editions absent, 2024 present."""
    h.server.on("GET", "/link/uscode/42/1983", httpx.Response(link_status))
    h.server.on("GET", "/packages/USCODE-2026-title42/summary", httpx.Response(404, json={}))
    h.server.on("GET", "/packages/USCODE-2025-title42/summary", httpx.Response(404, json={}))
    h.server.on("GET", f"/packages/{PKG_2024}/summary", json_response({"packageId": PKG_2024}))
    h.server.on("POST", "/search", httpx.Response(200, content=fixture("search_42_1983.json")))
    h.server.on(
        "GET",
        f"/packages/{PKG_2024}/granules/{GRANULE_1983}/summary",
        httpx.Response(200, content=fixture("granule_summary_42_1983.json")),
    )
    h.server.on(
        "GET",
        f"/packages/{PKG_2024}/granules/{GRANULE_1983}/htm",
        html_response(fixture("usc_42_1983.html")),
    )


# -- link-service happy path -------------------------------------------------------------------


def test_link_service_happy_path_needs_no_key(g):
    g.serve_link(42, "1983")
    section = g.client.get_usc_section(42, "1983")
    assert section is not None
    assert (section.title, section.section) == (42, "1983")
    assert section.citation == "42 U.S.C. § 1983"
    assert section.heading == "§1983. Civil action for deprivation of rights"
    assert section.text.startswith("Every person who, under color of any statute")
    assert section.text.endswith("shall be considered to be a statute of the District of Columbia.")
    assert section.source_credit.startswith("(R.S. §1979; Pub. L. 96–170, §1, Dec. 29, 1979")
    assert "Codification" in section.notes and "Pub. L. 104–317 inserted" in section.notes
    assert section.source_url == WWW + CONTENT_1983
    # Exactly the link request, then the content hop; the link request asks for HTML.
    assert [(r.url.host, r.url.path) for r in g.server.requests] == [
        ("www.govinfo.gov", "/link/uscode/42/1983"),
        ("www.govinfo.gov", CONTENT_1983),
    ]
    assert g.server.requests[0].url.params["link-type"] == "html"
    assert dict(g.server.requests[0].url.params) == {"link-type": "html"}
    assert g.server.requests[1].url.query == b""  # the redirect does not forward the query


def test_currency_is_surfaced(g):
    g.serve_link(42, "1983")
    section = g.client.get_usc_section(42, "1983")
    assert section.edition_year == 2024
    assert section.current_through == date(2025, 1, 6)
    assert section.last_modified == datetime(2026, 3, 12, 3, 38, 23, tzinfo=UTC)


@pytest.mark.parametrize(("title", "section_id"), [(28, "1331"), (15, "78j-1")])
def test_other_sections_parse(g, title, section_id):
    g.serve_link(title, section_id)
    section = g.client.get_usc_section(title, section_id)
    assert section.citation == f"{title} U.S.C. § {section_id}"
    assert section.current_through == date(2025, 1, 6)
    assert section.text and section.source_credit


def test_federal_question_text(g):
    g.serve_link(28, "1331")
    section = g.client.get_usc_section(28, "1331")
    assert section.heading == "§1331. Federal question"
    assert section.text == (
        "The district courts shall have original jurisdiction of all civil actions arising "
        "under the Constitution, laws, or treaties of the United States."
    )
    assert "Historical and Revision Notes" in section.notes
    assert "&quot;" not in section.notes and "&sect;" not in section.notes
    assert "§§30–43" in section.notes  # &sect;&sect;30&ndash;43


def test_suffix_section_keeps_structure_and_drops_inline_markers(g):
    g.serve_link(15, "78j-1")
    section = g.client.get_usc_section(15, "78j-1")
    assert section.heading == "§78j–1. Audit requirements"
    lines = section.text.split("\n")
    assert lines[0] == "(a) In general"
    assert "(1) procedures designed to provide reasonable assurance" in section.text
    assert "<!--" not in section.text and "PDFPage" not in section.text
    assert "in accordance with generally accepted" in section.text  # comment sat mid-sentence
    assert all(line == line.strip() and "  " not in line for line in lines)


def test_trimmed_large_section_fixture_parses():
    response = httpx.Response(
        200,
        content=fixture("usc_42_1396a_trimmed.html"),
        headers={"content-type": "text/html"},
        request=httpx.Request(
            "GET",
            WWW
            + "/content/pkg/USCODE-2024-title42/html/USCODE-2024-title42-chap7-subchapXIX-sec1396a.htm",
        ),
    )
    section = parse_usc_section(42, "1396a", True, response)
    assert section.heading.startswith("§1396a.")
    assert section.text.startswith("(a) Contents\nA State plan for medical assistance must—")
    assert "establishment and maintenance of personnel standards" in section.text
    assert section.current_through == date(2025, 1, 6)
    assert section.notes


def test_include_notes_false_drops_notes(g):
    g.serve_link(42, "1983")
    assert g.client.get_usc_section(42, "1983", include_notes=False).notes is None


def test_html_entities_and_whitespace():
    text = html_to_text(
        "<p class='x'>&sect;1983 &ndash; Smith &amp; Sons&#160;&mdash; &quot;quoted&quot; &lt;ok&gt;</p>"
        "<p>estab<!-- PDFPage:4016 -->lishment</p><br class='Q04'/><h4>(a)   In   general</h4>"
    )
    assert text.split("\n") == [
        '§1983 – Smith & Sons — "quoted" <ok>',
        "establishment",
        "(a) In general",
    ]


# -- not found ---------------------------------------------------------------------------------


def test_missing_section_returns_none_without_fallback(make_gov):
    g = make_gov(key=KEY)
    g.server.on("GET", "/link/uscode/42/999999", httpx.Response(400, content=b"error page"))
    assert g.client.get_usc_section(42, "999999") is None
    assert g.server.paths() == ["/link/uscode/42/999999"]  # a 400 never triggers the fallback
    assert g.api_requests() == []


# -- input validation --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "section"),
    [
        (0, "1"),
        (55, "1"),
        (-1, "1"),
        (True, "1"),
        ("42", "1"),
        (42, ""),
        (42, "-1"),
        (42, ".."),
        (42, "1983/../x"),
        (42, "19 83"),
        (42, "1983?x=1"),
        (42, "1983%2f"),
        (42, "198é"),
        (42, "1983\n"),
        (42, "a" * 33),
        (42, 1983),
    ],
)
def test_invalid_input_rejected_before_any_request(g, title, section):
    with pytest.raises(ValueError):
        g.client.get_usc_section(title, section)
    assert g.server.requests == []


# -- API key handling --------------------------------------------------------------------------


def test_key_only_goes_to_api_host_in_a_header(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/link/uscode/42/1983", httpx.Response(503))  # outage, retried then fallback
    section = g.client.get_usc_section(42, "1983")
    assert section is not None and section.edition_year == 2024
    assert g.api_requests()
    for request in g.api_requests():
        assert request.headers["x-api-key"] == KEY
    for request in g.www_requests():
        assert "x-api-key" not in request.headers
        assert KEY not in str(request.url) and KEY not in request.headers.get("authorization", "")
    for request in g.server.requests:  # never in any URL or body
        assert KEY not in str(request.url)
        assert KEY.encode() not in request.content
        assert "api_key" not in request.url.params


def test_link_service_path_never_sends_the_key_even_when_configured(make_gov):
    g = make_gov(key=KEY)
    g.serve_link(42, "1983")
    g.client.get_usc_section(42, "1983")
    assert g.hosts() == ["www.govinfo.gov"] * 2
    assert all("x-api-key" not in r.headers for r in g.server.requests)


def test_credential_is_scoped_to_api_origin(g):
    g.server.on("GET", "/link/uscode/42/1983", json_response({}))
    g.client._gw.request(
        "GET",
        f"{WWW}/link/uscode/42/1983",
        credential=Credential(API, "X-Api-Key", SecretStr(KEY)),
        parse=httpx.Response.json,
    )
    assert "x-api-key" not in g.server.requests[0].headers


def test_repr_and_logs_never_contain_the_key(make_gov, caplog):
    for name in ("", "httpx", "httpcore", "casescout"):
        caplog.set_level(logging.DEBUG, logger=name)
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.client.get_usc_section(42, "1983")
    assert KEY not in repr(g.client) and "set" in repr(g.client)
    assert KEY not in caplog.text


# -- API fallback ------------------------------------------------------------------------------


def test_fallback_flow_when_link_service_errors(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    section = g.client.get_usc_section(42, "1983")
    assert section is not None
    assert section.source_url == f"{API}/packages/{PKG_2024}/granules/{GRANULE_1983}/htm"
    assert section.edition_year == 2024 and section.current_through == date(2025, 1, 6)
    assert [(r.method, r.url.host, r.url.path) for r in g.server.requests] == [
        ("GET", "www.govinfo.gov", "/link/uscode/42/1983"),
        ("GET", "api.govinfo.gov", "/packages/USCODE-2026-title42/summary"),
        ("GET", "api.govinfo.gov", "/packages/USCODE-2025-title42/summary"),
        ("GET", "api.govinfo.gov", f"/packages/{PKG_2024}/summary"),
        ("POST", "api.govinfo.gov", "/search"),
        ("GET", "api.govinfo.gov", f"/packages/{PKG_2024}/granules/{GRANULE_1983}/summary"),
        ("GET", "api.govinfo.gov", f"/packages/{PKG_2024}/granules/{GRANULE_1983}/htm"),
    ]
    search = g.api_requests()[3]
    body = json.loads(search.content)
    assert body["offsetMark"] == "*" and "collection:USCODE" in body["query"]
    assert f"packageid:{PKG_2024}" in body["query"]
    assert search.headers["content-type"] == "application/json"
    # The API calls drew from the govinfo bucket, the link-service hop from the polite www one.
    assert g.budget.remaining(GOVINFO_API)["hour"] == 1000 - 6
    assert g.budget.remaining(GOVINFO_WWW)["minute"] == 1000 - 1


def test_fallback_after_link_outage_retries(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g, link_status=503)
    assert g.client.get_usc_section(42, "1983") is not None
    assert g.server.paths().count("/link/uscode/42/1983") == 4  # 4 attempts, then fallback


def test_content_for_a_different_title_is_refused_not_masked_by_fallback(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CASES[(28, "1331")][1]))
    g.server.on("GET", CASES[(28, "1331")][1], html_response(fixture("usc_28_1331.html")))
    # Title 28 content for a title-42 request: the redirect policy refuses it outright.
    with pytest.raises(DisallowedRequest):
        g.client.get_usc_section(42, "1983")
    assert g.api_requests() == []


def test_non_html_content_falls_back(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, httpx.Response(200, json={"x": 1}))
    assert g.client.get_usc_section(42, "1983") is not None
    assert g.api_requests()


def test_fallback_without_key_raises_clear_error(g):
    g.server.on("GET", "/link/uscode/42/1983", httpx.Response(500))
    with pytest.raises(MissingApiKeyError, match="GOVINFO_API_KEY") as info:
        g.client.get_usc_section(42, "1983")
    assert g.api_requests() == []
    assert isinstance(info.value.__cause__, SourceError)


def test_fallback_empty_search_is_inconclusive_not_none(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("POST", "/search", json_response({"count": 0, "results": [], "offsetMark": "x"}))
    with pytest.raises(DiscoveryInconclusive, match="no matching granule"):
        g.client.get_usc_section(42, "1983")


def test_fallback_ignores_search_hits_for_other_sections_or_packages(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    other = {
        "results": [
            {"packageId": PKG_2024, "granuleId": f"{PKG_2024}-chap21-sec19830"},
            {"packageId": "USCODE-2023-title42", "granuleId": GRANULE_1983},
        ],
        "offsetMark": "x",
    }
    g.server.on("POST", "/search", json_response(other))
    with pytest.raises(DiscoveryInconclusive):
        g.client.get_usc_section(42, "1983")


def test_fallback_mismatched_granule_summary_is_refused(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    bad = {"granuleId": GRANULE_1983, "download": {"txtLink": "https://evil.example.net/x/htm"}}
    g.server.on("GET", f"/packages/{PKG_2024}/granules/{GRANULE_1983}/summary", json_response(bad))
    with pytest.raises(SourceError, match="granule summary"):
        g.client.get_usc_section(42, "1983")
    assert not any(r.url.host == "evil.example.net" for r in g.server.requests)


def test_edition_probes_exhausted_is_inconclusive_not_none(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    for year in range(2022, 2027):
        g.server.on("GET", f"/packages/USCODE-{year}-title42/summary", httpx.Response(404, json={}))
    with pytest.raises(DiscoveryInconclusive, match="edition"):
        g.client.get_usc_section(42, "1983")
    assert len(g.api_requests()) == 5  # five probes, no search
    assert "POST" not in [r.method for r in g.server.requests]


# -- allowlist ---------------------------------------------------------------------------------


def test_every_request_of_both_paths_passes_the_allowlist(make_gov):
    g = make_gov(key=KEY)
    g.serve_link(42, "1983")
    g.client.get_usc_section(42, "1983")
    h2 = make_gov(key=KEY)
    serve_api_fallback(h2)
    assert h2.client.get_usc_section(42, "1983") is not None
    assert h2.api_requests()  # the fallback really ran (a shared cache cannot mask it)
    assert g.cache is not h2.cache
    for request in (*g.server.requests, *h2.server.requests):
        canonical_target(request)  # raises DisallowedRequest if not on the allowlist


@pytest.mark.parametrize(
    "url",
    [
        f"{WWW}/content/pkg/USCODE-2024-title42/xml/USCODE-2024-title42-chap21-subchapI-sec1983.xml",
        f"{WWW}/content/pkg/USCODE-2024-title42/pdf/USCODE-2024-title42-chap21-subchapI-sec1983.pdf",
        f"{API}/collections/USCODE/2024-01-01",
        f"{API}/collections",
        f"{API}/packages/{PKG_2024}/granules/{GRANULE_1983}/xml",
        f"{API}/packages/{PKG_2024}",
        f"{API}/packages/{PKG_2024}/summary?api_key={KEY}",
        f"{WWW}/link/uscode/42/1983?link-type=html&api_key={KEY}",
    ],
)
def test_refused_govinfo_urls_make_no_request(g, url):
    with pytest.raises(DisallowedRequest) as info:
        g.client._gw.request("GET", url, parse=lambda r: r)
    assert KEY not in str(info.value)
    assert g.server.requests == []


# -- redirects ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "location",
    [
        # xml/pdf renditions and other hosts are not on the allowlist
        f"{WWW}/content/pkg/USCODE-2024-title42/xml/USCODE-2024-title42-chap21-subchapI-sec1983.xml",
        f"{WWW}/content/pkg/USCODE-2024-title42/pdf/USCODE-2024-title42-chap21-subchapI-sec1983.pdf",
        "https://evil.example.net/content/pkg/USCODE-2024-title42/html/x.htm",
        "http://www.govinfo.gov" + CONTENT_1983,
        # allowlisted routes the link service has no business redirecting to
        f"{API}/packages/{PKG_2024}/summary",
        f"{API}/search",
        f"{WWW}/link/uscode/42/1983",
        # a different title's content
        f"{WWW}/content/pkg/USCODE-2024-title28/html/USCODE-2024-title28-chap85-sec1331.htm",
    ],
)
def test_redirect_hop_is_rechecked(make_gov, location):
    g = make_gov(key=KEY)
    g.server.on("GET", "/link/uscode/42/1983", redirect(location))
    with pytest.raises(DisallowedRequest):
        g.client.get_usc_section(42, "1983")
    assert g.server.paths() == ["/link/uscode/42/1983"]  # the destination is never contacted
    assert g.api_requests() == []  # a refused redirect is not an outage: no fallback


def test_govinfo_redirect_predicate_rejects_query():
    # Defense in depth: canonical_target already refuses a content URL carrying a query, but the
    # predicate itself must also reject one so the two checks can't drift apart.
    src = canonical_target(httpx.Request("GET", WWW + "/link/uscode/42/1983?link-type=html"))
    ok = canonical_target(httpx.Request("GET", WWW + CONTENT_1983))
    assert _check_govinfo_redirect(src, ok)
    assert not _check_govinfo_redirect(src, dataclasses.replace(ok, params=(("x", "1"),)))


def test_relative_location_is_followed(g):
    g.server.on("GET", "/link/uscode/42/1983", redirect(CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(fixture("usc_42_1983.html")))
    assert g.client.get_usc_section(42, "1983") is not None


def test_content_redirect_is_not_followed(g):
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, redirect(WWW + CONTENT_1983))
    with pytest.raises(DisallowedRequest):
        g.client.get_usc_section(42, "1983")


# -- caching -----------------------------------------------------------------------------------


def test_second_call_is_served_from_cache_with_original_fetch_time(g):
    g.serve_link(42, "1983")
    first = g.client.get_usc_section(42, "1983")
    g.clock.advance(10)  # still inside the budget window
    second = g.client.get_usc_section(42, "1983")
    assert len(g.server.requests) == 2  # nothing new on the wire
    assert g.budget.remaining(GOVINFO_WWW)["minute"] == 1000 - 2
    assert second.model_dump(exclude={"retrieved_at"}) == first.model_dump(exclude={"retrieved_at"})
    assert second.retrieved_at == datetime.fromtimestamp(T0, UTC)
    assert second.last_modified == datetime(2026, 3, 12, 3, 38, 23, tzinfo=UTC)
    assert second.source_url == WWW + CONTENT_1983


# -- budget & retries --------------------------------------------------------------------------


def test_link_path_uses_only_the_light_www_bucket(g):
    g.serve_link(42, "1983")
    g.client.get_usc_section(42, "1983")
    assert g.budget.remaining(GOVINFO_WWW)["minute"] == 1000 - 2
    assert g.budget.remaining(GOVINFO_API)["hour"] == 1000  # keyless path costs no API budget


def test_www_bucket_exhaustion_stops_without_fallback_or_extra_request(make_gov):
    g = make_gov(BudgetLimits(govinfo_www_per_minute=1), key=KEY)
    g.serve_link(42, "1983")
    with pytest.raises(BudgetExhausted):
        g.client.get_usc_section(42, "1983")
    assert g.server.paths() == ["/link/uscode/42/1983"]  # the content hop was never sent
    assert g.api_requests() == []


def test_api_bucket_exhaustion_raises(make_gov):
    g = make_gov(BudgetLimits(govinfo_per_hour=2, govinfo_www_per_minute=1000), key=KEY)
    serve_api_fallback(g)
    with pytest.raises(BudgetExhausted) as info:
        g.client.get_usc_section(42, "1983")
    assert info.value.window == "hour"
    assert len(g.api_requests()) == 2


def test_503_honors_retry_after(g):
    g.server.on(
        "GET",
        "/link/uscode/42/1983",
        httpx.Response(503, headers={"retry-after": "7"}),
        redirect(WWW + CONTENT_1983),
    )
    g.server.on("GET", CONTENT_1983, html_response(fixture("usc_42_1983.html")))
    assert g.client.get_usc_section(42, "1983") is not None
    assert g.clock.sleeps == [7.0]  # the header, not the exponential backoff


def test_503_with_long_retry_after_stops_instead_of_falling_back(make_gov):
    g = make_gov(key=KEY)
    g.server.on("GET", "/link/uscode/42/1983", httpx.Response(503, headers={"retry-after": "600"}))
    with pytest.raises(BudgetExhausted) as info:
        g.client.get_usc_section(42, "1983")
    assert info.value.retry_after == 600 and info.value.status_code == 503
    assert g.api_requests() == []


def test_503_without_retry_after_uses_backoff(g):
    g.server.on("GET", "/link/uscode/42/1983", httpx.Response(503), redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(fixture("usc_42_1983.html")))
    assert g.client.get_usc_section(42, "1983") is not None
    assert len(g.clock.sleeps) == 1 and g.clock.sleeps[0] > 0


def test_api_429_honors_retry_after_and_persists_cooldown(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on(
        "GET",
        "/packages/USCODE-2026-title42/summary",
        httpx.Response(429, headers={"retry-after": "3"}),
        httpx.Response(404, json={}),
    )
    assert g.client.get_usc_section(42, "1983") is not None
    assert 3.0 in g.clock.sleeps

    g2 = make_gov(key=KEY)
    serve_api_fallback(g2)
    g2.server.on(
        "GET",
        "/packages/USCODE-2026-title42/summary",
        httpx.Response(429, headers={"retry-after": "3600"}),
    )
    with pytest.raises(BudgetExhausted) as info:
        g2.client.get_usc_section(42, "1983")
    assert info.value.retry_after == 3600
    # The cooldown is persisted on the govinfo bucket: the next API call is refused locally.
    before = len(g2.server.requests)
    with pytest.raises(BudgetExhausted) as again:
        g2.client.get_usc_section(42, "1983")
    assert again.value.window == "cooldown"
    assert [r.url.host for r in g2.server.requests[before:]] == ["www.govinfo.gov"]


# -- parsing integrity -------------------------------------------------------------------------


def _response(body: bytes, url: str, content_type: str = "text/html", **headers: str):
    return httpx.Response(
        200,
        content=body,
        headers={"content-type": content_type, **headers},
        request=httpx.Request("GET", url),
    )


def test_parse_rejects_other_section_other_title_and_bad_urls():
    body = fixture("usc_42_1983.html")
    url = WWW + CONTENT_1983
    assert parse_usc_section(42, "1983", True, _response(body, url)).section == "1983"
    with pytest.raises(SourceError, match="different section"):
        parse_usc_section(42, "1984", True, _response(body, url))
    with pytest.raises(SourceError, match="different section"):
        parse_usc_section(28, "1983", True, _response(body, url))
    with pytest.raises(SourceError, match="location"):
        parse_usc_section(42, "1983", True, _response(body, "https://evil.example.net/x.htm"))
    with pytest.raises(SourceError, match="location"):
        parse_usc_section(42, "1983", True, _response(body, WWW + "/content/pkg/x.htm"))
    with pytest.raises(SourceError, match="HTML"):
        parse_usc_section(42, "1983", True, _response(body, url, "application/json"))


def test_parse_rejects_document_id_mismatch_and_missing_heading():
    url = WWW + CONTENT_1983
    body = fixture("usc_42_1983.html").replace(b"documentid:42_1983", b"documentid:42_1984")
    with pytest.raises(SourceError, match="document id"):
        parse_usc_section(42, "1983", True, _response(body, url))
    with pytest.raises(SourceError, match="document id"):
        parse_usc_section(42, "1983", True, _response(b"<html>login</html>", url))
    body = (
        fixture("usc_42_1983.html")
        .replace(b"field-start:head", b"field-start:nohead")
        .replace(b"field-end:head", b"field-end:nohead")
    )
    with pytest.raises(SourceError, match="heading"):
        parse_usc_section(42, "1983", True, _response(body, url))


@pytest.mark.parametrize(
    ("replacement", "expected"),
    [
        (b"currentthrough:20240301", date(2024, 3, 1)),
        (b"currentthrough:20251345", None),  # not a calendar date
        (b"", None),  # marker absent
    ],
)
def test_current_through_parsing(replacement, expected):
    body = fixture("usc_42_1983.html").replace(b"currentthrough:20250106", replacement)
    url = f"{WWW}/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-subchapI-sec1983.htm"
    section = parse_usc_section(42, "1983", True, _response(body, url))
    assert section.current_through == expected
    assert section.edition_year == 2023  # from the URL
    assert section.last_modified is None  # no header


def test_repealed_style_section_with_only_a_heading():
    body = (
        b"<html><body><!-- documentid:42_1983  currentthrough:20250106 -->"
        b'<!-- field-start:repealedhead --><h3 class="section-head">[&sect;1983. Repealed]</h3>'
        b"<!-- field-end:repealedhead --></body></html>"
    )
    section = parse_usc_section(42, "1983", True, _response(body, WWW + CONTENT_1983))
    assert section.heading == "[§1983. Repealed]" and section.disposition == "repealed"
    assert section.text == "" and section.source_credit is None and section.notes is None


def test_unparseable_last_modified_is_ignored():
    body = fixture("usc_42_1983.html")
    section = parse_usc_section(
        42, "1983", True, _response(body, WWW + CONTENT_1983, **{"last-modified": "yesterday-ish"})
    )
    assert section.last_modified is None


# -- configuration & wiring --------------------------------------------------------------------


def test_budget_limits_validation():
    with pytest.raises(ValueError):
        BudgetLimits(govinfo_per_hour=0)
    with pytest.raises(ValueError):
        BudgetLimits(govinfo_www_per_minute=0)
    assert BudgetLimits().govinfo_per_hour == 1000


def test_settings_defaults_and_ceiling(monkeypatch):
    monkeypatch.delenv("CASESCOUT_GOVINFO_PER_HOUR", raising=False)
    assert Settings(_env_file=None).govinfo_per_hour == 1000
    monkeypatch.setenv("CASESCOUT_GOVINFO_PER_HOUR", "36000")
    assert Settings(_env_file=None).govinfo_per_hour == 36000
    monkeypatch.setenv("CASESCOUT_GOVINFO_PER_HOUR", "36001")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
    monkeypatch.setenv("CASESCOUT_GOVINFO_PER_HOUR", "0")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_factory_builds_a_keyless_working_client(tmp_path, monkeypatch):
    monkeypatch.delenv("GOVINFO_API_KEY", raising=False)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", govinfo_per_hour=7)
    server = FakeServer()
    server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    server.on("GET", CONTENT_1983, html_response(fixture("usc_42_1983.html")))
    client = build_govinfo_client(settings, priority="query", transport=server.transport)
    assert client.get_usc_section(42, "1983").citation == "42 U.S.C. § 1983"
    assert client._gw.budget.limits.govinfo_per_hour == 7


# =============================================================================================
# Review round: bounded parsing, identity, hop-aware 400, key hygiene, cooldowns, discovery
# =============================================================================================

PREAMBLE = (
    "<html><head><title>x</title></head><body><span>42 U.S.C.</span>"
    "<!-- documentid:42_1983  usckey:42 currentthrough:20250106 documentPDFPage:1 -->"
    "<!-- field-start:head -->{head}<!-- field-end:head -->"
)
HEAD = '<h3 class="section-head">&sect;1983. Civil action for deprivation of rights</h3>'
STATUTE = (
    '<!-- field-start:statute --><p class="statutory-body">Every person who.</p>'
    "<!-- field-end:statute -->"
)
CREDIT = (
    '<!-- field-start:sourcecredit --><p class="source-credit">(R.S. &sect;1979.)</p>'
    "<!-- field-end:sourcecredit -->"
)
TAIL = "</body></html>"


def doc(*, head: str = HEAD, middle: str = STATUTE + CREDIT, tail: str = TAIL) -> bytes:
    return (PREAMBLE.format(head=head) + middle + tail).encode()


def specialised_head_doc(field: str, head_html: str, middle: str = "") -> bytes:
    """A document whose heading lives in a repealedhead/omittedhead field instead of ``head``."""
    text = PREAMBLE.format(head=head_html).replace("field-start:head", f"field-start:{field}")
    return (text.replace("field-end:head", f"field-end:{field}") + middle + TAIL).encode()


def parse_doc(body: bytes, title: int = 42, section: str = "1983") -> UscSection:
    return parse_usc_section(title, section, True, _response(body, WWW + CONTENT_1983))


def timed(fn, budget: float = 5.0):
    start = time.perf_counter()
    try:
        return fn()
    finally:
        assert time.perf_counter() - start < budget, "parsing was not bounded in time"


# -- 1. bounded time, unclosed fields, hostile inputs -------------------------------------------


def test_well_formed_synthetic_document_parses():
    section = parse_doc(doc())
    assert section.text == "Every person who."
    assert section.source_credit == "(R.S. §1979.)"


@pytest.mark.parametrize(
    "fragment",
    ["<!--" * 300_000, "<!-- " + "x" * 5000 + " -->", "a<!-- never closed"],
)
def test_html_to_text_rejects_unterminated_or_oversized_comments_fast(fragment):
    with pytest.raises(SourceError, match="comment"):
        timed(lambda: html_to_text(fragment))


@pytest.mark.parametrize(
    "fragment", ["<" * 500_000, "&" * 500_000, "< a " * 300_000, "&#;" * 200_000]
)
def test_html_to_text_is_linear_on_hostile_text(fragment):
    timed(lambda: html_to_text(fragment))


@pytest.mark.parametrize(
    "fragment",
    [
        "<a" * 500_000,
        "<a " * 300_000,
        '<a "' * 300_000,
        "<a '" + "x" * 5000,
        "<a " + "x" * 5000 + ">",
    ],
)
def test_html_to_text_rejects_unterminated_or_oversized_tags_fast(fragment):
    with pytest.raises(SourceError, match="tag"):
        timed(lambda: html_to_text(fragment))


def test_overlong_numeric_entity_is_a_value_free_source_error():
    body = doc(
        middle=f"<!-- field-start:statute --><p>&#{'9' * 6000};</p><!-- field-end:statute -->"
    )
    with pytest.raises(SourceError, match="entity") as info:
        parse_doc(body)
    assert "9999" not in str(info.value) and "9999" not in repr(info.value.args)


@pytest.mark.parametrize(
    ("middle", "message"),
    [
        ("<!-- field-start:statute --><p>cut off mid-field", "unclosed"),  # unclosed field
        (STATUTE.replace("<!-- field-end:statute -->", ""), "unclosed"),
        (STATUTE + STATUTE, "repeated"),
        ("<!-- field-end:statute --><!-- field-start:statute -->", "misordered"),
        ("<!-- field-start:statute -->" * 15_000, "repeated"),
        ("<!-- field-start:footnote -->" * 25_000, "too many markers"),
        ("<!-- documentid:42_1983 -->" * 15_000, "exactly one"),
    ],
)
def test_malformed_markup_is_rejected_in_bounded_time(middle, message):
    with pytest.raises(SourceError, match=message):
        timed(lambda: parse_doc(doc(middle=middle)))


def test_truncated_document_is_rejected():
    with pytest.raises(SourceError, match="truncated"):
        parse_doc(doc(tail=""))
    with pytest.raises(SourceError, match="truncated"):
        parse_doc(fixture("usc_42_1983.html")[:-200])


def test_unterminated_comment_in_a_full_document_is_rejected_fast():
    body = doc(middle=STATUTE + "<!--" * 200_000)
    with pytest.raises(SourceError, match="comment"):
        timed(lambda: parse_doc(body))


@pytest.mark.parametrize("payload", [b"[" * 200_000, b'{"a":' * 100_000, b"[" * 5000 + b"]" * 5000])
def test_deeply_nested_json_is_a_value_free_source_error(make_gov, payload):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on(
        "GET",
        "/packages/USCODE-2026-title42/summary",
        httpx.Response(200, content=payload, headers={"content-type": "application/json"}),
    )
    with pytest.raises(SourceError, match="package summary") as info:
        timed(lambda: g.client.get_usc_section(42, "1983"))
    assert not isinstance(info.value, RecursionError)
    assert "[[[" not in str(info.value)


def test_oversized_json_is_rejected(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    big = b'{"packageId": "x", "pad": "' + b"a" * 1_200_000 + b'"}'
    g.server.on("GET", "/packages/USCODE-2026-title42/summary", httpx.Response(200, content=big))
    with pytest.raises(SourceError):
        g.client.get_usc_section(42, "1983")


# -- 2. statute identity before caching ---------------------------------------------------------


def test_mixed_document_with_another_sections_heading_is_rejected():
    other = '<h3 class="section-head">&sect;1984. Something else entirely</h3>'
    with pytest.raises(SourceError, match="different section"):
        parse_doc(doc(head=other))


@pytest.mark.parametrize(
    "head",
    [
        "<h3>Civil action for deprivation of rights</h3>",  # no section number at all
        "<h3>1983. Civil action</h3>",  # no section sign
        "<h3></h3>",
    ],
)
def test_heading_without_the_section_number_is_rejected(head):
    with pytest.raises(SourceError, match="heading"):
        parse_doc(doc(head=head))


@pytest.mark.parametrize(
    ("section_id", "heading"),
    [
        ("78j-1", "§78j&ndash;1. Audit requirements"),
        ("1983", "&sect; 1983. Spaced"),
        ("1983", "§1983."),
    ],
)
def test_heading_number_is_normalized(section_id, heading):
    body = (
        PREAMBLE.format(head=f"<h3>{heading}</h3>").replace("42_1983", f"42_{section_id}")
        + STATUTE
        + TAIL
    ).encode()
    url = WWW + CASES[(42, "1983") if section_id == "1983" else (15, "78j-1")][1]
    body = body.replace(b"42_", b"15_") if section_id == "78j-1" else body
    title = 15 if section_id == "78j-1" else 42
    parsed = parse_usc_section(title, section_id, True, _response(body, url))
    assert parsed.section == section_id


def test_two_document_ids_are_rejected():
    body = doc(middle=STATUTE + "<!-- documentid:42_1984 currentthrough:20250106 -->")
    with pytest.raises(SourceError, match="exactly one"):
        parse_doc(body)


def test_genuine_repealed_section_without_statute_field_is_accepted():
    head = '<h3 class="section-head">[&sect;1983. Repealed. Pub. L. 1-1, Jan. 1, 2000]</h3>'
    section = parse_doc(specialised_head_doc("repealedhead", head, CREDIT))
    assert section.heading.endswith("Repealed. Pub. L. 1-1, Jan. 1, 2000]")
    assert section.text == "" and section.source_credit and section.disposition == "repealed"


def test_inconsistent_or_truncated_responses_leave_no_cache_row(make_gov):
    cases = {
        "mixed": doc(head="<h3>&sect;1984. Other</h3>"),
        "unclosed": doc(middle="<!-- field-start:statute --><p>cut"),
        "truncated": doc(tail=""),
    }
    for name, body in cases.items():
        g = make_gov()  # keyless: the fallback is unavailable, so the failure surfaces
        g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
        g.server.on("GET", CONTENT_1983, html_response(body))
        with pytest.raises(MissingApiKeyError):
            g.client.get_usc_section(42, "1983")
        assert g.cache.total_bytes() == 0, name
        with pytest.raises(MissingApiKeyError):  # and the next call refetches rather than hit
            g.client.get_usc_section(42, "1983")
        assert g.server.paths().count(CONTENT_1983) == 2, name


def test_a_valid_document_is_cached(make_gov):
    g = make_gov()
    g.serve_link(42, "1983")
    g.client.get_usc_section(42, "1983")
    assert g.cache.total_bytes() > 0


# -- 3. the 400 hop -----------------------------------------------------------------------------


def test_content_hop_400_is_not_not_found_and_goes_to_the_fallback(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, httpx.Response(400, content=b"bad"))
    section = g.client.get_usc_section(42, "1983")
    assert section is not None and section.source_url.startswith(API)
    assert g.api_requests()


def test_content_hop_400_without_key_is_an_error_not_none(g):
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, httpx.Response(400))
    with pytest.raises(MissingApiKeyError):
        g.client.get_usc_section(42, "1983")


def test_link_400_is_not_found_with_zero_api_requests(make_gov):
    g = make_gov(key=KEY)
    g.server.on("GET", "/link/uscode/42/999999", httpx.Response(400))
    assert g.client.get_usc_section(42, "999999") is None
    assert g.api_requests() == [] and len(g.server.requests) == 1


def test_gateway_error_records_the_failing_hop(g):
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, httpx.Response(400))
    with pytest.raises(SourceError) as info:
        g.client._gw.request(
            "GET", f"{LINK}/42/1983", params={"link-type": "html"}, parse=lambda r: r
        )
    assert (info.value.hop_host, info.value.hop_path) == ("www.govinfo.gov", CONTENT_1983)


# -- 4. key validation and exception confinement ------------------------------------------------


def _everywhere(exc: BaseException) -> str:
    chain = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(f"{cur!s}|{cur!r}|{cur.args!r}")
        cur = cur.__cause__ or cur.__context__
    return "\n".join(chain) + "".join(traceback.format_exception(exc))


@pytest.mark.parametrize(
    "bad",
    [
        f" {KEY}",
        f"{KEY}\n",
        f"{KEY} ",
        f"{KEY}\r\nX-Evil: 1",
        "short",
        KEY[:19],
        KEY + "x" * 70,
        KEY.replace("S", "é"),
        "KEY WITH SPACES INSIDE 00000000000000000000",
    ],
)
def test_malformed_key_is_rejected_value_free_before_any_api_request(make_gov, bad):
    g = make_gov(key=bad)
    serve_api_fallback(g)
    with pytest.raises(InvalidApiKeyError) as info:
        g.client.get_usc_section(42, "1983")
    assert g.api_requests() == []
    text = _everywhere(info.value)
    for fragment in {bad, bad.strip(), "X-Evil"}:
        assert fragment not in text
    assert "GOVINFO_API_KEY is malformed" in str(info.value)
    assert "SYNTHETICGOVINFO" not in repr(g.client)


def test_demo_key_is_accepted_for_manual_use(make_gov):
    g = make_gov(key="DEMO_KEY")
    serve_api_fallback(g)
    assert g.client.get_usc_section(42, "1983") is not None
    assert all(r.headers["x-api-key"] == "DEMO_KEY" for r in g.api_requests())


@pytest.mark.parametrize("bad", [f" {KEY}", f"{KEY}\n", "a\r\nb"])
def test_gateway_never_sends_a_malformed_credential_value(g, bad):
    with pytest.raises(SourceError, match="malformed") as info:
        g.client._gw.request(
            "GET",
            f"{API}/packages/{PKG_2024}/summary",
            credential=Credential(API, "X-Api-Key", SecretStr(bad)),
            parse=lambda r: r,
        )
    assert g.server.requests == []
    assert bad.strip() not in _everywhere(info.value)
    assert g.budget.remaining(GOVINFO_API)["hour"] == 1000  # and nothing was spent


def test_transport_failure_that_quotes_the_header_does_not_chain_the_key(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on(
        "GET",
        "/packages/USCODE-2026-title42/summary",
        httpx.LocalProtocolError(f"Illegal header value b'{KEY}'"),
    )
    with pytest.raises(SourceError, match="transport error") as info:
        g.client.get_usc_section(42, "1983")
    cur: BaseException | None = info.value
    while cur is not None:  # no transport exception (which can quote headers) is chained
        assert not isinstance(cur, httpx.HTTPError)
        cur = cur.__cause__ or cur.__context__
    assert KEY not in _everywhere(info.value)


def test_key_never_in_logs_during_transport_failures(make_gov, caplog):
    for name in ("", "httpx", "httpcore", "casescout"):
        caplog.set_level(logging.DEBUG, logger=name)
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/packages/USCODE-2026-title42/summary", httpx.ConnectError(f"boom {KEY}"))
    with pytest.raises(SourceError):
        g.client.get_usc_section(42, "1983")
    assert KEY not in caplog.text


# -- 5. cooldowns are processed before the body is judged ----------------------------------------


class _FailingStream(httpx.SyncByteStream):
    """A body that starts and then dies mid-read (connection reset / read timeout)."""

    def __iter__(self):
        yield b"partial"
        raise httpx.ReadError("connection reset")


JUNK_BODIES = {
    "compressed": {"content": gzip.compress(b"x" * 100), "content-encoding": "gzip"},
    "oversized": {"content": b"x" * 70_000},
    "valid": {"content": b"slow down"},
    "nested": {"content": b"[" * 60_000},  # fits the hint limit, overflows a JSON parser
    "stream-fails": {"stream": _FailingStream()},
}


def _hint_response(status: int, body: str, wait: str | None = "3600"):
    """A responder (not a pre-built Response, which a mock server would decode and re-wrap)."""
    spec = dict(JUNK_BODIES[body])
    stream = spec.pop("stream", None)
    content = spec.pop("content", b"")

    def respond(request: httpx.Request) -> httpx.Response:
        headers = {**spec} if wait is None else {"retry-after": wait, **spec}
        return httpx.Response(
            status,
            headers=headers,
            stream=stream if stream is not None else httpx.ByteStream(content),
        )

    return respond


def _second_process(g: Harness) -> ApiBudget:
    """Another process sharing the same SQLite budget file."""
    return ApiBudget(
        g.budget._path, GENEROUS, clock=g.clock, sleep=g.clock.sleep, monotonic=g.clock
    )


@pytest.mark.parametrize("body", sorted(JUNK_BODIES))
@pytest.mark.parametrize("status", [429, 503])
def test_www_rate_limit_persists_cooldown_and_never_falls_back(make_gov, status, body):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/link/uscode/42/1983", _hint_response(status, body))
    with pytest.raises(BudgetExhausted) as info:
        g.client.get_usc_section(42, "1983")
    assert info.value.retry_after == 3600 and info.value.status_code == status
    assert g.api_requests() == []  # throttling is not an outage: no fallback
    # A second process on the same file sees the cooldown on the www bucket only.
    other = _second_process(g)
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(GOVINFO_WWW, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"
    other.acquire([Charge(GOVINFO_API, 1)], Priority.QUERY)  # the other bucket is usable
    # And this process refuses locally, without touching the network.
    sent = len(g.server.requests)
    with pytest.raises(BudgetExhausted):
        g.client.get_usc_section(42, "1983")
    assert len(g.server.requests) == sent


@pytest.mark.parametrize("body", sorted(JUNK_BODIES))
@pytest.mark.parametrize("status", [429, 503])
def test_api_rate_limit_persists_cooldown_on_the_api_bucket_only(make_gov, status, body):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/packages/USCODE-2026-title42/summary", _hint_response(status, body))
    with pytest.raises(BudgetExhausted) as info:
        g.client.get_usc_section(42, "1983")
    assert info.value.retry_after == 3600
    other = _second_process(g)
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(GOVINFO_API, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"
    other.acquire([Charge(GOVINFO_WWW, 1)], Priority.QUERY)  # the link service stays usable
    g.serve_link(42, "1983")
    assert g.client.get_usc_section(42, "1983") is not None  # keyless path still works


@pytest.mark.parametrize("body", sorted(JUNK_BODIES))
@pytest.mark.parametrize("status", [429, 503])
def test_courtlistener_rate_limit_persists_cooldown_despite_junk_body(h, status, body):
    h.server.on("GET", "/api/rest/v4/clusters/1/", _hint_response(status, body))
    with pytest.raises(BudgetExhausted) as info:
        h.client.get_cluster(1)
    assert info.value.retry_after == 3600
    other = ApiBudget(
        h.budget._path, GENEROUS, clock=h.clock, sleep=h.clock.sleep, monotonic=h.clock
    )
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(CL_API, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"
    sent = len(h.server.requests)
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(1)
    assert len(h.server.requests) == sent


def test_503_retry_after_within_limits_is_honored_with_a_junk_body(g):
    g.server.on(
        "GET",
        "/link/uscode/42/1983",
        _hint_response(503, "compressed", wait="4"),
        redirect(WWW + CONTENT_1983),
    )
    g.server.on("GET", CONTENT_1983, html_response(fixture("usc_42_1983.html")))
    assert g.client.get_usc_section(42, "1983") is not None
    assert g.clock.sleeps == [4.0]


# -- 6. inconclusive discovery -------------------------------------------------------------------


def _full_page(n: int) -> dict:
    return {
        "results": [
            {"packageId": PKG_2024, "granuleId": f"{PKG_2024}-chap{n}x{i}-sec{9000 + i}"}
            for i in range(100)
        ],
        "offsetMark": f"mark{n}",
    }


def test_search_pages_exhausted_with_continuation_is_inconclusive(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    pages = iter(range(10))
    g.server.on("POST", "/search", lambda r: json_response(_full_page(next(pages))))
    with pytest.raises(DiscoveryInconclusive, match="more results remain"):
        g.client.get_usc_section(42, "1983")
    assert [r.method for r in g.api_requests()].count("POST") == 3
    marks = [json.loads(r.content)["offsetMark"] for r in g.api_requests() if r.method == "POST"]
    assert marks == ["*", "mark0", "mark1"]


def test_short_page_with_next_page_still_counts_as_continuation(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    page = {"results": [], "offsetMark": "m", "nextPage": "https://api.govinfo.gov/search?x"}
    g.server.on("POST", "/search", json_response(page))
    with pytest.raises(DiscoveryInconclusive, match="more results remain"):
        g.client.get_usc_section(42, "1983")


def test_discovery_inconclusive_is_a_source_error_and_never_none(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("POST", "/search", json_response({"results": []}))
    with pytest.raises(SourceError):
        g.client.get_usc_section(42, "1983")
    assert issubclass(DiscoveryInconclusive, SourceError)


# -- 7. JSON vs form charging ---------------------------------------------------------------------


def test_courtlistener_lookup_still_charges_per_citation_on_its_form(h):
    keys = [CitationKey(volume="999", reporter="F.4th", page=str(n)) for n in (1, 2, 3)]
    h.server.on("POST", "/api/rest/v4/citation-lookup/", json_response([]))
    h.client.citation_lookup(keys)
    assert h.budget.remaining(CL_LOOKUP)["minute"] == 1000 - 3


def test_govinfo_search_charges_exactly_one_api_unit(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("POST", "/search", httpx.Response(200, content=fixture("search_42_1983.json")))
    g.client.get_usc_section(42, "1983")
    posts = [r for r in g.api_requests() if r.method == "POST"]
    assert len(posts) == 1
    assert g.budget.remaining(GOVINFO_API)["hour"] == 1000 - len(g.api_requests())


def test_json_body_is_refused_on_a_courtlistener_route(h):
    batch = {"text": "1 U.S. 1\n2 U.S. 2\n3 U.S. 3"}
    with pytest.raises(DisallowedRequest):
        h.client._gw.request("POST", f"{CL}/citation-lookup/", json=batch, parse=lambda r: r)
    assert h.server.requests == []
    assert h.budget.remaining(CL_LOOKUP)["minute"] == 1000  # nothing was charged


@pytest.mark.parametrize(
    ("method", "url"),
    [("GET", f"{API}/packages/{PKG_2024}/summary"), ("POST", f"{WWW}/link/uscode/42/1983")],
)
def test_json_body_is_refused_everywhere_but_govinfo_search(g, method, url):
    with pytest.raises(DisallowedRequest):
        g.client._gw.request(method, url, json={"a": 1}, parse=lambda r: r)
    assert g.server.requests == []


def test_data_and_json_together_are_refused(g):
    with pytest.raises(ValueError):
        g.client._gw.request("POST", f"{API}/search", json={}, data={"a": "b"}, parse=lambda r: r)


# -- 8. granule id safety ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "granule",
    [
        f"{PKG_2024}-chap21-sec1983/../x",
        f"{PKG_2024}-chap21-sec1983?x=1",
        f"{PKG_2024}-chap21-sec1983%2f",
        "-" + GRANULE_1983,
        GRANULE_1983 + "a" * 200,
        f"{PKG_2024}-chap21-sec1983\n",
        "",
        None,
        123,
    ],
)
def test_malformed_granule_id_is_rejected_and_not_cached(make_gov, granule):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    bad = {"results": [{"packageId": PKG_2024, "granuleId": granule}], "offsetMark": "m"}
    g.server.on("POST", "/search", json_response(bad))
    for _ in range(2):
        with pytest.raises(SourceError) as info:
            g.client.get_usc_section(42, "1983")
        assert not isinstance(info.value, DiscoveryInconclusive)
    posts = [r for r in g.api_requests() if r.method == "POST"]
    assert len(posts) == 2  # the malformed page was not cached as a miss
    assert not any("/../" in str(r.url) or "%2f" in str(r.url).lower() for r in g.server.requests)


@pytest.mark.parametrize(
    "page",
    [
        {"results": [{"packageId": PKG_2024, "granuleId": GRANULE_1983}] * 101},
        {"results": ["not-a-dict"]},
        {"results": {"a": 1}},
        {"results": [], "offsetMark": "m" * 1025},
        {"results": [], "offsetMark": 12},
        {"results": [{"granuleId": GRANULE_1983}]},
    ],
)
def test_malformed_search_page_shapes_are_errors_not_misses(make_gov, page):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("POST", "/search", json_response(page))
    with pytest.raises(SourceError) as info:
        g.client.get_usc_section(42, "1983")
    assert not isinstance(info.value, DiscoveryInconclusive)


# =============================================================================================
# Round 2: status-first error handling, strict statute text, real repealed markup, cursors
# =============================================================================================

CONTENT_18_1 = "/content/pkg/USCODE-2023-title18/html/USCODE-2023-title18-partI-chap1-sec1.htm"


def _field_doc(
    *, head=HEAD, statute: str = STATUTE, credit: str = CREDIT, notes: str = ""
) -> bytes:
    return doc(head=head, middle=statute + credit + notes)


NOTES = "<!-- field-start:notes --><p class='note-body'>Editorial note.</p><!-- field-end:notes -->"


# -- A1. 429/503 are classified from status + header, whatever the body does ------------------


def test_cooldown_needs_no_body_even_when_the_stream_dies(make_gov):
    g = make_gov(key=KEY)
    g.server.on("GET", "/link/uscode/42/1983", _hint_response(429, "stream-fails"))
    with pytest.raises(BudgetExhausted):  # not a retried transport error
        g.client.get_usc_section(42, "1983")
    assert len(g.server.requests) == 1
    with pytest.raises(BudgetExhausted) as blocked:
        _second_process(g).acquire([Charge(GOVINFO_WWW, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"


def test_courtlistener_429_with_nested_body_and_no_header_does_not_overflow(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", _hint_response(429, "nested", wait=None))
    with pytest.raises(BudgetExhausted) as info:  # handled as a 429, not a RecursionError
        h.client.get_cluster(1)
    assert info.value.status_code == 429
    assert len(h.server.requests) > 1  # it was retried on the fallback wait


def test_courtlistener_503_with_a_dying_stream_still_persists_the_cooldown(h):
    h.server.on("GET", "/api/rest/v4/clusters/1/", _hint_response(503, "stream-fails"))
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(1)
    other = ApiBudget(
        h.budget._path, GENEROUS, clock=h.clock, sleep=h.clock.sleep, monotonic=h.clock
    )
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(CL_API, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"


# -- A2. a link-endpoint 400 is "not found" from status + hop alone ---------------------------


@pytest.mark.parametrize("body", ["compressed", "oversized", "nested", "stream-fails", "valid"])
def test_link_400_is_none_whatever_the_body_does(make_gov, body):
    g = make_gov(key=KEY)
    g.server.on("GET", "/link/uscode/42/999999", _hint_response(400, body, wait=None))
    assert g.client.get_usc_section(42, "999999") is None
    assert g.api_requests() == [] and len(g.server.requests) == 1


@pytest.mark.parametrize("body", ["compressed", "oversized", "stream-fails"])
def test_content_hop_400_still_falls_back_whatever_the_body_does(make_gov, body):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, _hint_response(400, body, wait=None))
    assert g.client.get_usc_section(42, "1983") is not None
    assert g.api_requests()


def test_error_status_with_compressed_body_reports_the_status_not_the_encoding(g):
    g.server.on("GET", "/link/uscode/42/1983", _hint_response(500, "compressed", wait=None))
    with pytest.raises(MissingApiKeyError, match="HTTP 500"):
        g.client.get_usc_section(42, "1983")


# -- B3. deterministic heading parsing ---------------------------------------------------------


@pytest.mark.parametrize(
    "heading",
    [
        "§" * 1_000_000,
        "§" * 500_000 + " ",
        "[" * 1_000_000,
        "§ " * 400_000,
        "§" + "1" * 1_000_000,
        "§" + "1" * 33 + ". x",
        "§§1983. range",
        "§1983 no period",
        "§.",
        "",
    ],
)
def test_hostile_headings_are_rejected_in_bounded_time(heading):
    with pytest.raises(SourceError, match="heading|different section"):
        timed(lambda: parse_doc(doc(head=f"<h3>{heading}</h3>")))


# -- B4. disjoint, ordered fields; real text required -------------------------------------------


@pytest.mark.parametrize(
    "middle",
    [
        # notes opens inside the statute
        "<!-- field-start:statute --><p>Law.</p><!-- field-start:notes --><p>note</p>"
        "<!-- field-end:statute --><!-- field-end:notes -->",
        # notes nested entirely inside the statute
        "<!-- field-start:statute --><!-- field-start:notes --><p>Editorial.</p>"
        "<!-- field-end:notes --><p>Law.</p><!-- field-end:statute -->",
        # misordered: notes before the statute
        NOTES + STATUTE,
        # misordered: source credit before the statute
        CREDIT + STATUTE,
    ],
)
def test_overlapping_or_misordered_fields_are_rejected(middle):
    with pytest.raises(SourceError, match="overlapping|misordered"):
        parse_doc(doc(middle=middle))


def test_statute_opening_inside_the_head_field_is_rejected():
    inside = "<!-- field-start:statute --><p>Law.</p><!-- field-end:statute -->"
    body = PREAMBLE.format(head=HEAD).replace(
        "<!-- field-end:head -->", inside + "<!-- field-end:head -->"
    )
    with pytest.raises(SourceError, match="overlapping"):
        parse_doc((body + TAIL).encode())


def test_editorial_notes_are_never_extracted_as_statutory_text():
    body = doc(
        middle="<!-- field-start:statute --><p>Law.</p><!-- field-start:notes -->"
        "<p>Editorial note.</p><!-- field-end:statute --><!-- field-end:notes -->"
    )
    with pytest.raises(SourceError):
        parse_doc(body)


@pytest.mark.parametrize(
    "statute",
    [
        "<!-- field-start:statute --><!-- field-end:statute -->",
        "<!-- field-start:statute --><p>  &#160; </p><!-- field-end:statute -->",
        "<!-- field-start:statute --><script>x</script><!-- field-end:statute -->",
        "",  # no statute field at all
    ],
)
def test_active_heading_without_statutory_text_is_rejected_and_not_cached(make_gov, statute):
    body = _field_doc(statute=statute)
    with pytest.raises(SourceError, match="no statutory text"):
        parse_doc(body)
    g = make_gov()
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(body))
    with pytest.raises(MissingApiKeyError):
        g.client.get_usc_section(42, "1983")
    assert g.cache.total_bytes() == 0


def test_overlapping_fields_leave_no_cache_row(make_gov):
    body = doc(
        middle="<!-- field-start:statute --><p>Law.</p><!-- field-start:notes --><p>n</p>"
        "<!-- field-end:statute --><!-- field-end:notes -->"
    )
    g = make_gov()
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(body))
    with pytest.raises(MissingApiKeyError):
        g.client.get_usc_section(42, "1983")
    assert g.cache.total_bytes() == 0


# -- B5. real repealed markup (18 U.S.C. 1, repealedhead / "18_[1" / "[§1.") --------------------


def _parse_18_1(body: bytes | None = None, title: int = 18, section: str = "1") -> UscSection:
    body = body if body is not None else fixture("usc_18_1_repealed.html")
    return parse_usc_section(title, section, True, _response(body, WWW + CONTENT_18_1))


def test_real_repealed_section_parses_as_a_disposition():
    section = _parse_18_1()
    assert section.disposition == "repealed"
    assert section.text == ""
    assert section.heading.startswith("[§1. Repealed. Pub. L. 98–473")
    assert (section.title, section.section, section.edition_year) == (18, "1", 2023)
    assert section.current_through == date(2024, 1, 3)
    assert section.citation == "18 U.S.C. § 1"
    assert "Statutory Notes and Related Subsidiaries" in section.notes
    assert "Short Title of 2023 Amendment" in section.notes


def test_repealed_section_is_still_identity_checked():
    with pytest.raises(SourceError, match="different section|document id"):
        _parse_18_1(section="2")
    with pytest.raises(SourceError, match="document id|different section"):
        _parse_18_1(title=17)
    swapped = fixture("usc_18_1_repealed.html").replace(
        b"[&sect;1. Repealed", b"[&sect;2. Repealed"
    )
    with pytest.raises(SourceError, match="different section"):
        _parse_18_1(swapped)
    other_id = fixture("usc_18_1_repealed.html").replace(b"documentid:18_[1", b"documentid:18_[2")
    with pytest.raises(SourceError, match="document id"):
        _parse_18_1(other_id)


def test_repealed_section_end_to_end_is_cached(make_gov):
    g = make_gov()
    g.server.on("GET", "/link/uscode/18/1", redirect(WWW + CONTENT_18_1))
    g.server.on("GET", CONTENT_18_1, html_response(fixture("usc_18_1_repealed.html")))
    first = g.client.get_usc_section(18, "1")
    assert first.disposition == "repealed" and g.cache.total_bytes() > 0
    assert g.client.get_usc_section(18, "1") is not None
    assert g.server.paths().count(CONTENT_18_1) == 1


@pytest.mark.parametrize(
    ("field", "word"), [("repealedhead", "Repealed"), ("omittedhead", "Omitted")]
)
def test_synthetic_head_fields_carry_the_disposition(field, word):
    # SYNTHETIC: a minimal document using the documented repealedhead/omittedhead field names.
    body = (
        f"<html><body><!-- documentid:42_[1983 currentthrough:20250106 -->"
        f"<!-- field-start:{field} --><h3>[&sect;1983. {word}. Pub. L. 1-1]</h3>"
        f"<!-- field-end:{field} --></body></html>"
    ).encode()
    section = parse_doc(body)
    assert section.disposition == word.lower() and section.text == ""


def test_unsupported_empty_heading_is_not_a_disposition():
    head = '<h3 class="section-head">&sect;1983. Civil action for deprivation of rights</h3>'
    with pytest.raises(SourceError, match="no statutory text"):
        parse_doc(doc(head=head, middle=CREDIT))


@pytest.mark.parametrize(
    "word", ["Transferred", "Omitted", "Renumbered", "Reserved", "Expired", "Repealed", "Vacant"]
)
def test_a_catchline_word_never_makes_an_ordinary_head_heading_only(word, make_gov):
    body = doc(head=f"<h3>&sect;1983. {word}</h3>", middle=CREDIT)
    with pytest.raises(SourceError, match="no statutory text"):
        parse_doc(body)
    g = make_gov()
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(body))
    with pytest.raises(MissingApiKeyError):
        g.client.get_usc_section(42, "1983")
    assert g.cache.total_bytes() == 0


@pytest.mark.parametrize("word", ["Vacant", "Reserved", "Omitted", "Repealed", "Transferred"])
def test_active_text_under_a_dispositional_catchline_has_no_disposition(word):
    section = parse_doc(doc(head=f"<h3>&sect;1983. {word} rights and duties</h3>"))
    assert section.disposition is None and section.text


def test_active_sections_carry_no_disposition():
    assert parse_doc(doc()).disposition is None


# -- B6. non-content HTML and quoted attributes -------------------------------------------------


def test_script_and_style_contents_are_excluded_from_statute_text():
    statute = (
        "<!-- field-start:statute --><p>Real law.</p>"
        '<script type="text/javascript">alert("INJECTED1")</script >'
        "<style>.x{content:'INJECTED2'}</style>"
        "<SCRIPT>INJECTED3</SCRIPT><p>More law.</p><!-- field-end:statute -->"
    )
    section = parse_doc(_field_doc(statute=statute))
    assert section.text == "Real law.\nMore law."
    assert "INJECTED" not in section.text


def test_gt_inside_quoted_attributes_does_not_leak_markup_into_text():
    statute = (
        "<!-- field-start:statute -->"
        "<p>Before <a title=\"x > y\" href='a>b'>linked</a> after.</p>"
        '<p class="a>b">Second.</p><!-- field-end:statute -->'
    )
    section = parse_doc(_field_doc(statute=statute))
    assert section.text == "Before linked after.\nSecond."


@pytest.mark.parametrize(
    "bad",
    [
        "<script>never closed",
        "<style>never closed",
        '<p title="never closed>text</p>',
        "<p " + "x" * 5000 + ">",
        "<!never closed",
        "<p <b>>nested</p>",
    ],
)
def test_malformed_tags_and_raw_text_elements_are_rejected(bad):
    statute = f"<!-- field-start:statute -->{bad}<!-- field-end:statute -->"
    with pytest.raises(SourceError):
        parse_doc(_field_doc(statute=statute))


def test_declarations_and_stray_angle_brackets_are_handled():
    statute = (
        "<!-- field-start:statute --><!DOCTYPE x><?xml version='1.0'?>"
        "<p>If a &lt; b and 3 < 4 then c.</p><!-- field-end:statute -->"
    )
    assert parse_doc(_field_doc(statute=statute)).text == "If a < b and 3 < 4 then c."


@pytest.mark.parametrize("digits", [17, 40, 6000])
def test_overlong_numeric_references_are_rejected_before_unescape(digits):
    statute = f"<!-- field-start:statute --><p>&#{'1' * digits};</p><!-- field-end:statute -->"
    with pytest.raises(SourceError, match="entity"):
        parse_doc(_field_doc(statute=statute))
    hexed = f"<!-- field-start:statute --><p>&#x{'F' * digits};</p><!-- field-end:statute -->"
    with pytest.raises(SourceError, match="entity"):
        parse_doc(_field_doc(statute=hexed))


def test_normal_numeric_references_still_decode():
    statute = (
        "<!-- field-start:statute --><p>a&#8211;b&#x2014;c&#0000160;d</p><!-- field-end:statute -->"
    )
    assert parse_doc(_field_doc(statute=statute)).text == "a–b—c d"


# -- cursor encoding ------------------------------------------------------------------------


@pytest.mark.parametrize("mark", ["\\ud800", "ab\\udc00cd", "\\udbff\\udbff"])
def test_non_utf8_pagination_cursor_is_rejected_and_not_cached(make_gov, mark):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    raw = ('{"results": [], "nextPage": "x", "offsetMark": "' + mark + '"}').encode("ascii")
    g.server.on("POST", "/search", httpx.Response(200, content=raw))
    for _ in range(2):
        with pytest.raises(SourceError, match="search") as info:
            g.client.get_usc_section(42, "1983")
        assert not isinstance(info.value, DiscoveryInconclusive)
    posts = [r for r in g.api_requests() if r.method == "POST"]
    assert len(posts) == 2  # never cached, never replayed into a request body
    assert all(b"\\ud8" not in p.content for p in posts)


def test_unicode_cursor_that_encodes_is_still_accepted(make_gov):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    pages = iter([{"results": [], "nextPage": "x", "offsetMark": "café"}])
    g.server.on(
        "POST",
        "/search",
        lambda r: json_response(next(pages, json.loads(fixture("search_42_1983.json")))),
    )
    assert g.client.get_usc_section(42, "1983") is not None


# =============================================================================================
# Final round: no guessed dispositions, real-comment markers only, header-only 429s
# =============================================================================================

CONTENT_5_3348 = (
    "/content/pkg/USCODE-2023-title5/html/"
    "USCODE-2023-title5-partIII-subpartB-chap33-subchapIII-sec3348.htm"
)


def _parse_5_3348(body: bytes | None = None) -> UscSection:
    body = body if body is not None else fixture("usc_5_3348_vacant_office.html")
    return parse_usc_section(5, "3348", True, _response(body, WWW + CONTENT_5_3348))


def _without_statute(body: bytes) -> bytes:
    start = body.index(b"<!-- field-start:statute -->")
    end = body.index(b"<!-- field-end:statute -->") + len(b"<!-- field-end:statute -->")
    return body[:start] + body[end:]


def test_active_vacant_office_section_has_no_disposition():
    section = _parse_5_3348()
    assert section.heading == "§3348. Vacant office"
    assert section.disposition is None
    assert section.text.startswith("(a) In this section—")
    assert section.current_through == date(2024, 1, 3) and section.edition_year == 2023


def test_vacant_office_without_its_body_is_rejected():
    body = fixture("usc_5_3348_vacant_office.html")
    with pytest.raises(SourceError, match="no statutory text"):
        _parse_5_3348(_without_statute(body))
    emptied = body.replace(b"<!-- field-start:statute -->", b"<!-- field-start:statute -->\n", 1)
    start = emptied.index(b"<!-- field-start:statute -->") + len(b"<!-- field-start:statute -->")
    end = emptied.index(b"<!-- field-end:statute -->")
    with pytest.raises(SourceError, match="no statutory text"):
        _parse_5_3348(emptied[:start] + emptied[end:])


def test_vacant_office_without_its_body_leaves_no_cache_row(make_gov):
    g = make_gov()
    g.server.on("GET", "/link/uscode/5/3348", redirect(WWW + CONTENT_5_3348))
    g.server.on(
        "GET",
        CONTENT_5_3348,
        html_response(_without_statute(fixture("usc_5_3348_vacant_office.html"))),
    )
    with pytest.raises(MissingApiKeyError):
        g.client.get_usc_section(5, "3348")
    assert g.cache.total_bytes() == 0


def test_vacant_office_with_its_body_is_cached_with_no_disposition(make_gov):
    g = make_gov()
    g.server.on("GET", "/link/uscode/5/3348", redirect(WWW + CONTENT_5_3348))
    g.server.on("GET", CONTENT_5_3348, html_response(fixture("usc_5_3348_vacant_office.html")))
    assert g.client.get_usc_section(5, "3348").disposition is None
    assert g.cache.total_bytes() > 0


def test_specialised_heading_fields_still_work_for_the_real_repealed_section():
    assert _parse_18_1().disposition == "repealed"


# -- 2. markers only inside real comments -------------------------------------------------------

FAKE_STATUTE = "<!-- field-start:statute -->HIDDEN LAW<!-- field-end:statute -->"


@pytest.mark.parametrize(
    "middle",
    [
        f'<p title="{FAKE_STATUTE}">visible</p>',
        f"<p title='{FAKE_STATUTE}'>visible</p>",
        f'<a href="x" data-a="{FAKE_STATUTE}" data-b=\'{FAKE_STATUTE}\'>x</a>',
    ],
)
def test_markers_inside_attribute_values_are_not_statute_text(middle, make_gov):
    body = doc(middle=CREDIT + middle)  # no genuine statute field in this document
    with pytest.raises(SourceError, match="no statutory text"):
        parse_doc(body)
    g = make_gov()
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(body))
    with pytest.raises(MissingApiKeyError):
        g.client.get_usc_section(42, "1983")
    assert g.cache.total_bytes() == 0


@pytest.mark.parametrize(
    "inert",
    [
        '<p title="<!-- field-end:statute -->">x</p>',
        '<p title="<!-- documentid:42_1984 currentthrough:20250101 -->">x</p>',
        "<p title='<!-- field-start:notes -->'>x</p>",
    ],
)
def test_inert_lookalike_markers_do_not_disturb_a_genuine_document(inert):
    statute = (
        f"<!-- field-start:statute --><p>Real law.</p>{inert}<p>More law.</p>"
        "<!-- field-end:statute -->"
    )
    section = parse_doc(_field_doc(statute=statute))
    assert section.text.startswith("Real law.")
    assert section.current_through == date(2025, 1, 6)  # the genuine documentid, not a fake one
    assert "HIDDEN" not in section.text


def test_a_marker_comment_hidden_in_an_attribute_cannot_end_the_real_field():
    statute = (
        "<!-- field-start:statute --><p>Real law.</p>"
        '<p title="<!-- field-end:statute -->NOT-STATUTE">tail</p><!-- field-end:statute -->'
    )
    assert parse_doc(_field_doc(statute=statute)).text == "Real law.\ntail"


@pytest.mark.parametrize(
    "junk", ['<div class="x', "<p " + "x" * 5000, "<!-- never closed", "<script>never closed"]
)
def test_malformed_markup_anywhere_in_the_document_is_rejected_in_bounded_time(junk):
    body = (PREAMBLE.format(head=HEAD) + STATUTE + junk + TAIL).encode()
    with pytest.raises(SourceError):
        timed(lambda: parse_doc(body))


@pytest.mark.parametrize(
    ("name", "title", "section_id", "path"),
    [
        ("usc_15_78j-1.html", 15, "78j-1", CASES[(15, "78j-1")][1]),
        ("usc_28_1331.html", 28, "1331", CASES[(28, "1331")][1]),
        (
            "usc_42_1396a_trimmed.html",
            42,
            "1396a",
            "/content/pkg/USCODE-2024-title42/html/USCODE-2024-title42-chap7-sec1396a.htm",
        ),
    ],
)
def test_real_documents_still_parse_quickly_under_the_whole_document_scan(
    name, title, section_id, path
):
    response = _response(fixture(name), WWW + path)
    section = timed(lambda: parse_usc_section(title, section_id, True, response))
    assert section.text


# -- 3. a govinfo 429 with Retry-After never waits on the body -----------------------------------


class _TripwireStream(httpx.SyncByteStream):
    """Counts how often the gateway iterates the body (and would stall if it did)."""

    def __init__(self) -> None:
        self.reads = 0

    def __iter__(self):
        self.reads += 1
        raise httpx.ReadTimeout("body stalled")
        yield b""  # pragma: no cover


def _tripwire_429(stream: _TripwireStream, wait: str | None = "3600", body_type: str = ""):
    def respond(request: httpx.Request) -> httpx.Response:
        headers = {} if wait is None else {"retry-after": wait}
        return httpx.Response(429, headers=headers, stream=stream)

    return respond


@pytest.mark.parametrize("host", ["www", "api"])
def test_govinfo_429_with_retry_after_does_not_touch_the_body(make_gov, host):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    stream = _TripwireStream()
    path = "/link/uscode/42/1983" if host == "www" else "/packages/USCODE-2026-title42/summary"
    g.server.on("GET", path, _tripwire_429(stream))
    with pytest.raises(BudgetExhausted) as info:
        g.client.get_usc_section(42, "1983")
    assert info.value.retry_after == 3600
    assert stream.reads == 0  # the cooldown did not wait for (or depend on) the stream
    bucket = GOVINFO_WWW if host == "www" else GOVINFO_API
    other = _second_process(g)
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(bucket, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"
    sent = len(g.server.requests if host == "www" else g.api_requests())
    with pytest.raises(BudgetExhausted):
        g.client.get_usc_section(42, "1983")
    # honored locally too: nothing more is sent to the cooled-down host
    assert len(g.server.requests if host == "www" else g.api_requests()) == sent


def test_govinfo_429_without_a_usable_header_still_tries_the_body_hint(make_gov):
    for wait in (None, "soon", "-5"):
        g = make_gov(key=KEY)
        stream = _TripwireStream()
        g.server.on("GET", "/link/uscode/42/1983", _tripwire_429(stream, wait=wait))
        with pytest.raises(BudgetExhausted):
            g.client.get_usc_section(42, "1983")
        assert stream.reads >= 1, wait
        # The failed hint read is harmless: the fallback pause still lands on the bucket.
        with pytest.raises(BudgetExhausted):
            _second_process(g).acquire([Charge(GOVINFO_WWW, 1)], Priority.QUERY)


def test_courtlistener_429_still_reads_its_body_to_pick_the_bucket(h):
    reads: list[int] = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            reads.append(1)
            yield b'{"detail": "Request was throttled."}'

    h.server.on(
        "GET",
        "/api/rest/v4/clusters/1/",
        lambda r: httpx.Response(429, headers={"retry-after": "3600"}, stream=Body()),
    )
    with pytest.raises(BudgetExhausted):
        h.client.get_cluster(1)
    assert reads  # the body told us this is the plain API bucket, not citation lookup
    other = ApiBudget(
        h.budget._path, GENEROUS, clock=h.clock, sleep=h.clock.sleep, monotonic=h.clock
    )
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(CL_API, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"
    other.acquire([Charge(CL_LOOKUP, 1)], Priority.QUERY)  # lookup bucket untouched


# =============================================================================================
# Last round: RCDATA/RAWTEXT contexts, ASCII-only end tags, raw-byte Retry-After
# =============================================================================================


def _assert_rejected_and_uncached(make_gov, body: bytes, match: str) -> None:
    with pytest.raises(SourceError, match=match):
        parse_doc(body)
    g = make_gov()
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on("GET", CONTENT_1983, html_response(body))
    with pytest.raises(MissingApiKeyError):  # the keyless client surfaces the rejection
        g.client.get_usc_section(42, "1983")
    assert g.cache.total_bytes() == 0


@pytest.mark.parametrize(
    "wrap",
    [
        "<script>{}</script>",
        '<script type="text/javascript">{}</script>',
        "<style>{}</style>",
        "<title>{}</title>",
        "<TITLE>{}</TITLE>",
        "<textarea>{}</textarea>",
        '<TextArea name="a>b" rows=3>{}</tEXTarea >',
        "<xmp>{}</xmp>",
        "<iframe>{}</iframe>",
        "<noembed>{}</noembed>",
        "<noframes>{}</noframes>",
        "<title>{}</title\n>",
    ],
)
def test_comment_like_text_inside_a_special_element_rejects_the_document(wrap, make_gov):
    # Marker-looking text inside a raw-text/RCDATA element is never a marker, and since such a
    # region might be double-escaped we do not model, the whole document is refused.
    body = doc(middle=CREDIT + wrap.format(FAKE_STATUTE))  # no genuine statute field
    _assert_rejected_and_uncached(make_gov, body, "comment inside")


@pytest.mark.parametrize("name", ["title", "textarea", "script", "style"])
def test_a_marker_pair_in_a_special_element_cannot_reach_a_genuine_statute(name, make_gov):
    statute = (
        f"<!-- field-start:statute --><p>Real law.</p><{name}>{FAKE_STATUTE}</{name}>"
        "<p>More law.</p><!-- field-end:statute -->"
    )
    _assert_rejected_and_uncached(make_gov, _field_doc(statute=statute), "comment inside")


@pytest.mark.parametrize(
    "body",
    [
        # classic double-escaped script data, with markers after the first apparent </script>
        f"<script><!--<script>x</script>{FAKE_STATUTE}</script>",
        f"<script>var a = '<!--';</script>{FAKE_STATUTE}",
        f"<script><!-- x --></script>{FAKE_STATUTE}",
        f"<style><!-- x --></style>{FAKE_STATUTE}",
        f"<title><!-- x --></title>{FAKE_STATUTE}",
        f"<textarea><!--</textarea>{FAKE_STATUTE}",
        "<script>a<!--b</script><p>text</p>",
    ],
)
def test_double_escape_trigger_inside_a_special_element_rejects_the_document(body, make_gov):
    _assert_rejected_and_uncached(make_gov, doc(middle=CREDIT + body), "comment inside")


@pytest.mark.parametrize("name", ["script", "style", "title", "textarea", "xmp"])
@pytest.mark.parametrize(
    "end_attrs",
    [
        ' foo=">"',  # a ">" inside a quoted attribute of the end tag
        " foo='>'",
        " foo",
        "/",
        " /",
        " / ",
        ' a="1" b="2"',
        "\tfoo=1\n",
        "\x00",
    ],
)
def test_attributed_or_oddly_closed_end_tags_reject_the_document(name, end_attrs, make_gov):
    body = doc(middle=CREDIT + f"<{name}>x</{name}{end_attrs}>{FAKE_STATUTE}</{name}>")
    _assert_rejected_and_uncached(make_gov, body, "end tag|unterminated|comment inside")


def test_the_reported_attributed_end_tag_case_is_rejected_with_a_clear_reason(make_gov):
    body = doc(middle=CREDIT + f'<script>x</script foo=">">{FAKE_STATUTE}')
    _assert_rejected_and_uncached(make_gov, body, "unsupported script end tag")


@pytest.mark.parametrize(
    "lookalike",
    [
        "</\u017fcript>",  # long s: matches "s" under Unicode case folding
        "</script\u00a0>",  # no-break space is not HTML whitespace
        "</script\u2003>",  # em space
        "</script\u0085>",  # next line
        "</scr\u0131pt>",  # dotless i
        "</SCRIPT\u3000>",  # ideographic space
    ],
)
def test_unicode_lookalike_end_tags_do_not_end_a_script_skip(lookalike):
    statute = (
        "<!-- field-start:statute --><p>Law.</p>"
        f'<script>var a = "{lookalike}<p>HIDDEN</p>";</script><p>More.</p>'
        "<!-- field-end:statute -->"
    )
    assert parse_doc(_field_doc(statute=statute)).text == "Law.\nMore."  # skipped to the real end


@pytest.mark.parametrize("name", ["title", "textarea", "style", "xmp", "noframes"])
def test_unicode_lookalike_end_tags_in_other_special_elements(name):
    statute = (
        f"<!-- field-start:statute --><p>Law.</p><{name}>x</\u017f{name[1:]}><p>HIDDEN</p>"
        f"</{name}><p>More.</p><!-- field-end:statute -->"
    )
    assert parse_doc(_field_doc(statute=statute)).text == "Law.\nMore."


@pytest.mark.parametrize(
    "end", ["</script>", "</SCRIPT>", "</script >", "</script\t\n>", "</script \n\t >", "</ScRiPt>"]
)
def test_plain_end_tags_with_only_ascii_whitespace_still_end_the_skip(end):
    body = _field_doc(
        statute=f"<!-- field-start:statute --><script>x{end}<p>Law.</p><!-- field-end:statute -->"
    )
    assert parse_doc(body).text == "Law."


@pytest.mark.parametrize("bad", ["<title>never closed", "<textarea>never closed", "<plaintext>x"])
def test_unterminated_rcdata_or_plaintext_is_rejected(bad):
    with pytest.raises(SourceError):
        parse_doc(
            _field_doc(statute=f"<!-- field-start:statute -->{bad}<!-- field-end:statute -->")
        )


def test_many_partial_end_tags_stay_linear():
    junk = "</script " * 200_000
    body = (PREAMBLE.format(head=HEAD) + STATUTE + "<script>" + junk + TAIL).encode()
    with pytest.raises(SourceError, match="unsupported script end tag"):
        timed(lambda: parse_doc(body))


def test_tag_names_end_at_ascii_whitespace_only():
    # "<script >" is a different (unknown) element in HTML, so its contents are markup.
    statute = (
        "<!-- field-start:statute --><p>Law.</p><script >kept</script >"
        "<!-- field-end:statute -->"
    )
    assert parse_doc(_field_doc(statute=statute)).text == "Law.\nkept"


# -- 2. a malformed Retry-After cannot bypass the fallback cooldown -------------------------------

MALFORMED_RETRY_AFTER = [
    b"\xff\xfe\xfd",  # not text in any encoding httpx tries first
    "٣٦٠٠".encode(),  # Arabic-Indic digits: float() would accept them
    b"3600\xe9",
    "ÿ".encode("latin-1") + b"abc",
    b"\x80",
    "soon™".encode(),
]


def _raw_header_429(value: bytes):
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, headers=[(b"retry-after", value), (b"content-type", b"text/plain")], content=b"x"
        )

    return respond


@pytest.mark.parametrize("value", MALFORMED_RETRY_AFTER)
@pytest.mark.parametrize("host", ["www", "api"])
def test_non_ascii_retry_after_still_writes_the_fallback_cooldown(make_gov, host, value):
    g = make_gov(key=KEY)
    serve_api_fallback(g)
    path = "/link/uscode/42/1983" if host == "www" else "/packages/USCODE-2026-title42/summary"
    g.server.on("GET", path, _raw_header_429(value))
    with pytest.raises(BudgetExhausted) as info:  # not a UnicodeEncodeError
        g.client.get_usc_section(42, "1983")
    assert info.value.status_code == 429
    assert info.value.retry_after == 60  # the govinfo default, since the header was unusable
    bucket = GOVINFO_WWW if host == "www" else GOVINFO_API
    other = _second_process(g)
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(bucket, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"


@pytest.mark.parametrize("value", MALFORMED_RETRY_AFTER)
def test_courtlistener_non_ascii_retry_after_still_writes_a_cooldown(h, value):
    h.server.on("GET", "/api/rest/v4/clusters/1/", _raw_header_429(value))
    with pytest.raises(BudgetExhausted) as info:
        h.client.get_cluster(1)
    assert info.value.status_code == 429
    # CourtListener's short default pause fits a normal wait deadline, so give the second
    # process none: it must be refused by the persisted cooldown rather than sleep through it.
    other = ApiBudget(
        h.budget._path,
        dataclasses.replace(GENEROUS, query_max_wait=0),
        clock=h.clock,
        sleep=h.clock.sleep,
        monotonic=h.clock,
    )
    with pytest.raises(BudgetExhausted) as blocked:
        other.acquire([Charge(CL_API, 1)], Priority.QUERY)
    assert blocked.value.window == "cooldown"


def test_valid_retry_after_beside_a_non_ascii_header_is_still_honored(make_gov):
    g = make_gov(key=KEY)
    g.server.on(
        "GET",
        "/link/uscode/42/1983",
        lambda r: httpx.Response(
            429, headers=[(b"x-note", b"\xff\xfe"), (b"retry-after", b"1200")], content=b""
        ),
    )
    with pytest.raises(BudgetExhausted) as info:
        g.client.get_usc_section(42, "1983")
    assert info.value.retry_after == 1200


def test_non_ascii_header_on_a_successful_response_does_not_crash(g):
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on(
        "GET",
        CONTENT_1983,
        lambda r: httpx.Response(
            200,
            headers=[
                (b"content-type", b"text/html"),
                (b"last-modified", b"Th\xfc, 12 Mar 2026 03:38:23 GMT"),
            ],
            content=fixture("usc_42_1983.html"),
        ),
    )
    section = g.client.get_usc_section(42, "1983")
    assert section is not None  # an unreadable Last-Modified is ignored, never fatal
    assert g.client.get_usc_section(42, "1983").text == section.text  # and the cache replay works


def test_retry_after_parser_never_raises_on_odd_values():
    from casescout.sources.http import parse_retry_after

    for value in ["", None, "soon", "٣٦٠٠", "nan", "inf", "-1", "1e999", "Wed, 99 Foo 2026", "é"]:
        assert parse_retry_after(value, 0.0) is None
    assert parse_retry_after("30", 100.0)[0] == 30
    assert parse_retry_after("Thu, 01 Jan 1970 00:10:00 GMT", 0.0)[0] == 600


# -- Last-Modified with an out-of-range component ---------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "Thu, 12 Mar 99999999999999999999 03:38:23 GMT",
        "Thu, 12 Mar 2026 03:38:23 +9999999999999999999999",
        "Thu, 99999999999999999999 Mar 2026 03:38:23 GMT",
        "Thu, 12 Mar 2026 99999999999999999999:38:23 GMT",
        "Thu, 12 Mar 2026 03:38:23 +99999999999",  # ValueError flavour: still just absent
    ],
)
def test_out_of_range_last_modified_is_an_absent_timestamp_not_a_failure(g, value):
    g.server.on("GET", "/link/uscode/42/1983", redirect(WWW + CONTENT_1983))
    g.server.on(
        "GET",
        CONTENT_1983,
        lambda r: httpx.Response(
            200,
            headers={"content-type": "text/html", "last-modified": value},
            content=fixture("usc_42_1983.html"),
        ),
    )
    section = g.client.get_usc_section(42, "1983")
    assert section is not None and section.last_modified is None
    assert section.text.startswith("Every person who")
    replay = g.client.get_usc_section(42, "1983")  # served from cache with the same header
    assert replay.last_modified is None and replay.text == section.text
    assert g.cache.total_bytes() > 0  # and the statute itself was cached normally
