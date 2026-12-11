"""Read-only egress allowlist (hard rule H2, ARCHITECTURE §10.1).

Every request is reduced to a ``Target`` (scheme, host, port, *raw wire* path, sorted params) and
checked against an enumerated set of exact routes. Ambiguous paths (any percent-encoding, ``\\``,
``;``, ``.``/``..`` or empty segments) are refused before matching, so the path we validate is the
path the server sees. ``AllowlistTransport`` repeats the check at the transport boundary as
defence in depth; the gateway checks each hop first, before cache lookup and budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from casescout.sources.errors import DisallowedRequest

_DIGITS = r"[0-9]{1,12}"
_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_CL = "/api/rest/v4"


@dataclass(frozen=True, slots=True)
class AllowRule:
    host: str
    method: str
    path: re.Pattern[str]  # must fully match the raw path (no query)
    # Permitted query-parameter names; ``None`` means unrestricted (CourtListener routes).
    params: frozenset[str] | None = None


def _rule(host: str, method: str, pattern: str, params: frozenset[str] | None = None) -> AllowRule:
    return AllowRule(host, method, re.compile(pattern), params)


_GOV_PKG = rf"/packages/{_NAME}"
GOVINFO_API_HOST = "api.govinfo.gov"
GOVINFO_WWW_HOST = "www.govinfo.gov"
# Link service (``/link/uscode/{title}/{section}``) and the HTML content it redirects to. The
# content pattern is public so the gateway's redirect policy uses exactly the allowlist's shape.
GOVINFO_LINK_PATH = re.compile(r"/link/uscode/(?P<title>[0-9]{1,3})/[0-9A-Za-z.-]{1,32}/?")
GOVINFO_CONTENT_PATH = re.compile(
    rf"/content/pkg/USCODE-[0-9]{{4}}-title(?P<title>[0-9]{{1,3}})/html/{_NAME}\.htm"
)
_NO_PARAMS: frozenset[str] = frozenset()

ALLOWLIST: tuple[AllowRule, ...] = (
    # CourtListener: exact collection and detail routes only.
    _rule("www.courtlistener.com", "GET", rf"{_CL}/search/"),
    _rule("www.courtlistener.com", "GET", rf"{_CL}/opinions-cited/"),
    _rule("www.courtlistener.com", "GET", rf"{_CL}/opinions/{_DIGITS}/"),
    _rule("www.courtlistener.com", "GET", rf"{_CL}/clusters/{_DIGITS}/"),
    _rule("www.courtlistener.com", "GET", rf"{_CL}/courts/"),
    _rule("www.courtlistener.com", "GET", rf"{_CL}/courts/[a-z0-9]{{2,20}}/"),
    _rule("www.courtlistener.com", "POST", rf"{_CL}/citation-lookup/"),
    # govinfo (federal US Code only). No XML renditions exist for USCODE, and no ``/collections``:
    # the edition year is found by probing ``/packages/{pkg}/summary``. The API key travels in a
    # header, so no route accepts an ``api_key`` query parameter.
    _rule(GOVINFO_API_HOST, "GET", rf"{_GOV_PKG}/(summary|htm|mods)", _NO_PARAMS),
    _rule(GOVINFO_API_HOST, "GET", rf"{_GOV_PKG}/granules/{_NAME}/(summary|htm)", _NO_PARAMS),
    _rule(GOVINFO_API_HOST, "POST", r"/search", _NO_PARAMS),  # JSON body; read-only discovery
    AllowRule(GOVINFO_WWW_HOST, "GET", GOVINFO_LINK_PATH, frozenset({"link-type", "year"})),
    AllowRule(GOVINFO_WWW_HOST, "GET", GOVINFO_CONTENT_PATH, _NO_PARAMS),
)

_BAD_PATH_CHARS = re.compile(r"[%\\;\x00-\x20\x7f]")


@dataclass(frozen=True, slots=True)
class Target:
    """The canonical, validated identity of a request (auth and other headers are excluded)."""

    method: str
    scheme: str
    host: str
    port: int
    path: str
    params: tuple[tuple[str, str], ...]  # sorted, duplicate-free

    @property
    def origin(self) -> str:
        return f"{self.scheme}://{self.host}" + ("" if self.port == 443 else f":{self.port}")


def _raw_path_and_query(url: httpx.URL) -> tuple[str, str | None]:
    """Raw path and raw query; the query is ``None`` when there is no ``?`` at all."""
    raw = url.raw_path.decode("ascii", errors="replace")
    path, sep, query = raw.partition("?")
    return path, (query if sep else None)


def _validate_path(path: str, where: str) -> None:
    if (
        not path.startswith("/")
        or _BAD_PATH_CHARS.search(path)
        or "//" in path
        or any(seg in (".", "..") for seg in path.split("/"))
    ):
        raise DisallowedRequest(f"ambiguous request path refused: {where}")


def canonical_target(request: httpx.Request, rules: tuple[AllowRule, ...] = ALLOWLIST) -> Target:
    """Validate ``request`` against the allowlist and return its canonical ``Target``.

    Raises ``DisallowedRequest`` (message: method, host, path only; never the query or credentials).
    """
    url = request.url
    method = request.method.upper()
    where = f"{method} {url.host}{url.path}"
    if url.scheme != "https" or url.port not in (None, 443) or url.userinfo or url.fragment:
        raise DisallowedRequest(f"request not allowed (scheme/port/userinfo): {where}")
    path, query = _raw_path_and_query(url)
    _validate_path(path, where)
    host = url.host.lower()
    rule = next(
        (r for r in rules if r.host == host and r.method == method and r.path.fullmatch(path)),
        None,
    )
    if rule is None:
        raise DisallowedRequest(f"request not on the read-only allowlist: {where}")
    params = sorted(url.params.multi_items())
    names = [name for name, _ in params]
    if len(names) != len(set(names)) or "" in names:
        raise DisallowedRequest(f"ambiguous query parameters refused: {where}")
    if rule.params is not None and (
        not set(names) <= rule.params
        # Judge the raw string too: "?", "?;" and "?&" parse to zero names and would slip through.
        or (query is not None and (not rule.params or not names or ";" in query))
    ):
        raise DisallowedRequest(f"query parameter not allowed on this route: {where}")
    return Target(method, url.scheme, host, 443, path, tuple(params))


def check_request(request: httpx.Request, rules: tuple[AllowRule, ...] = ALLOWLIST) -> None:
    canonical_target(request, rules)


class AllowlistTransport(httpx.BaseTransport):
    def __init__(
        self,
        inner: httpx.BaseTransport | None = None,
        rules: tuple[AllowRule, ...] = ALLOWLIST,
    ) -> None:
        self._inner = inner if inner is not None else httpx.HTTPTransport()
        self._rules = rules

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        check_request(request, self._rules)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()
