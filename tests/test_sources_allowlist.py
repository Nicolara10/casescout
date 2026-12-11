import re

import httpx
import pytest

from casescout.sources import AllowlistTransport, DisallowedRequest, allowlist
from casescout.sources.allowlist import canonical_target
from conftest import CL, FakeServer, json_response


def make_client(server: FakeServer) -> httpx.Client:
    return httpx.Client(transport=AllowlistTransport(server.transport), follow_redirects=False)


ALLOWED = [
    ("GET", f"{CL}/search/?q=x"),
    ("GET", f"{CL}/opinions/1/"),
    ("GET", f"{CL}/opinions/910001/?fields=id,type"),
    ("GET", f"{CL}/clusters/1/"),
    ("GET", f"{CL}/opinions-cited/?citing_opinion=1"),
    ("GET", f"{CL}/courts/"),
    ("GET", f"{CL}/courts/ca11/"),
    ("POST", f"{CL}/citation-lookup/"),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42/summary"),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42/htm"),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42/mods"),
    (
        "GET",
        "https://api.govinfo.gov/packages/USCODE-2023-title42/granules/USCODE-2023-title42-sec1/summary",
    ),
    (
        "GET",
        "https://api.govinfo.gov/packages/USCODE-2023-title42/granules/USCODE-2023-title42-sec1/htm",
    ),
    ("POST", "https://api.govinfo.gov/search"),
    ("GET", "https://www.govinfo.gov/link/uscode/42/1983"),
    ("GET", "https://www.govinfo.gov/link/uscode/42/1983?link-type=html"),
    ("GET", "https://www.govinfo.gov/link/uscode/15/78j-1?link-type=html&year=2024"),
    (
        "GET",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983.htm",
    ),
]


@pytest.mark.parametrize(("method", "url"), ALLOWED)
def test_allowed(method, url):
    server = FakeServer()
    server.on(method, httpx.URL(url).path, json_response({}))
    resp = make_client(server).request(method, url)
    assert resp.status_code == 200
    assert len(server.requests) == 1


REFUSED = [
    ("PUT", f"{CL}/opinions/1/"),
    ("DELETE", f"{CL}/opinions/1/"),
    ("PATCH", f"{CL}/clusters/1/"),
    ("POST", f"{CL}/opinions/"),
    ("POST", f"{CL}/search/"),
    ("GET", f"{CL}/citation-lookup/"),
    ("GET", f"{CL}/dockets/1/"),
    ("GET", "https://www.courtlistener.com/api/rest/v3/search/"),
    ("GET", "https://www.courtlistener.com/admin/"),
    ("GET", "https://example.com/api/rest/v4/search/"),
    ("GET", "https://www.courtlistener.com.evil.test/api/rest/v4/search/"),
    ("GET", "http://www.courtlistener.com/api/rest/v4/search/"),
    ("GET", "https://www.courtlistener.com:8443/api/rest/v4/search/"),
    ("GET", "https://user:pw@www.courtlistener.com/api/rest/v4/search/"),
    ("POST", "https://www.govinfo.gov/link/uscode/42/1983"),
    ("GET", "https://api.govinfo.gov/collections"),
    ("GET", "https://api.govinfo.gov/collections/USCODE/2024-01-01"),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42"),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42/xml"),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42/granules"),
    (
        "GET",
        "https://api.govinfo.gov/packages/USCODE-2023-title42/granules/USCODE-2023-title42-sec1",
    ),
    (
        "GET",
        "https://api.govinfo.gov/packages/USCODE-2023-title42/granules/USCODE-2023-title42-sec1/xml",
    ),
    ("GET", "https://api.govinfo.gov/packages/USCODE-2023-title42/summary?api_key=SECRET"),
    ("POST", "https://api.govinfo.gov/search?api_key=SECRET"),
    ("GET", "https://www.govinfo.gov/link/uscode/42/1983?api_key=SECRET"),
    ("GET", "https://www.govinfo.gov/link/uscode/42/1983?link-type=xml&link-type=html"),
    ("GET", "https://www.govinfo.gov/link/uscode/42/1983?extra=1"),
    ("GET", "https://www.govinfo.gov/link/uscode/0042x/1983"),
    ("GET", "https://www.govinfo.gov/link/statute/117/1"),
    (
        "GET",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/xml/USCODE-2023-title42-chap21-sec1983.xml",
    ),
    (
        "GET",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/pdf/USCODE-2023-title42-chap21-sec1983.pdf",
    ),
    (
        "GET",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983.htm?x=1",
    ),
    (
        "GET",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983",
    ),
    ("GET", "https://www.govinfo.gov/content/pkg/CFR-2023-title42/html/CFR-2023-title42.htm"),
    # Exact routes only: no broad wildcard suffixes.
    ("GET", f"{CL}/opinions/"),  # collection listing is not needed
    ("GET", f"{CL}/opinions/abc/"),
    ("GET", f"{CL}/opinions/1"),
    ("GET", f"{CL}/opinions/1/extra/"),
    ("GET", f"{CL}/clusters/1/sub/"),
    ("GET", f"{CL}/search"),
    ("GET", f"{CL}/search/extra/"),
    ("GET", f"{CL}/opinions-cited/1/"),
    # Ambiguous paths: percent-encoding, backslash, dot segments, empty segments.
    ("GET", f"{CL}/opinions/1%2F/"),
    ("GET", f"{CL}/opinions/1%2f/"),
    ("GET", f"{CL}/opinions/%2e%2e/search/"),
    ("GET", f"{CL}/opinions/%2E/1/"),
    ("GET", f"{CL}/opinions/1%5C/"),
    ("GET", f"{CL}/opinions/1\\/"),
    ("GET", f"{CL}//search/"),
    ("GET", f"{CL}/search//"),
    ("GET", f"{CL}/opinions/1;x/"),
    ("GET", f"{CL}/%73earch/"),
    # Ambiguous duplicate query parameters.
    ("GET", f"{CL}/search/?q=a&q=b"),
]


@pytest.mark.parametrize(("method", "url"), REFUSED)
def test_refused_with_zero_calls(method, url):
    server = FakeServer()
    with pytest.raises(DisallowedRequest):
        make_client(server).request(method, url)
    assert server.requests == []


@pytest.mark.parametrize(("method", "url"), REFUSED)
def test_canonical_target_refuses_the_same_requests(method, url):
    with pytest.raises(DisallowedRequest):
        canonical_target(httpx.Request(method, url))


def test_route_matching_uses_raw_path_even_without_the_prefilter(monkeypatch):
    monkeypatch.setattr(allowlist, "_validate_path", lambda path, where: None)
    with pytest.raises(DisallowedRequest, match="not on the read-only allowlist"):
        canonical_target(httpx.Request("GET", f"{CL}/%73earch/"))


@pytest.mark.parametrize("separator", ["%2F", "%2f"])
def test_ambiguity_guard_rejects_encoded_separator_even_with_a_matching_rule(separator):
    request = httpx.Request("GET", f"{CL}/opinions{separator}1/")
    path = f"/api/rest/v4/opinions{separator}1/"
    rules = (allowlist.AllowRule(request.url.host, "GET", re.compile(re.escape(path))),)
    with pytest.raises(DisallowedRequest, match="ambiguous request path"):
        canonical_target(request, rules)


def test_canonical_target_is_stable_and_excludes_auth():
    a = canonical_target(
        httpx.Request("GET", f"{CL}/search/?b=2&a=1", headers={"Authorization": "Token one"})
    )
    b = canonical_target(
        httpx.Request("GET", f"{CL}/search/?a=1&b=2", headers={"Authorization": "Token two"})
    )
    assert a == b
    assert a.params == (("a", "1"), ("b", "2"))
    assert a.origin == "https://www.courtlistener.com"


def test_error_message_has_no_query_string():
    with pytest.raises(DisallowedRequest) as info:
        make_client(FakeServer()).get("https://example.com/x?q=secret-text&token=abc")
    assert "secret-text" not in str(info.value)
    assert "abc" not in str(info.value)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983.htm?",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983.htm?;",
        "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983.htm?&",
        "https://api.govinfo.gov/packages/USCODE-2023-title42/summary?",
        "https://api.govinfo.gov/packages/USCODE-2023-title42/summary?&",
        "https://www.govinfo.gov/link/uscode/42/1983?",
        "https://www.govinfo.gov/link/uscode/42/1983?;",
        "https://www.govinfo.gov/link/uscode/42/1983?&",
        "https://www.govinfo.gov/link/uscode/42/1983?link-type=html;year=2024",
    ],
)
def test_empty_or_separator_only_raw_query_is_refused_on_restricted_routes(url):
    server = FakeServer()
    with pytest.raises(DisallowedRequest):
        make_client(server).request("GET", url)
    assert server.requests == []
