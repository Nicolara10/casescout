"""CourtListener REST v4 client (ARCHITECTURE §3, §6.2, §10).

Returns DTOs from ``casescout.sources.models``. Notes on the API (verified against the docs):

* ``Authorization: Token <token>`` is required; anonymous calls return 401. The token is attached
  only to requests whose origin is exactly ``https://www.courtlistener.com``.
* There is no batch fetch (``id__in`` is not supported): fetch opinions/clusters one at a time.
* Search and the database endpoints page 20 at a time through opaque ``next`` cursor URLs. A
  ``next`` URL is followed only if it is the same origin and endpoint and differs from the original
  request by the pagination parameters (``cursor``, ``page``) alone.
* Citation Lookup accepts up to 250 citations (64k chars) per request and throttles at 60
  citations/minute; it also counts against the ordinary request throttle.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial
from typing import Any, TypeVar
from urllib.parse import parse_qsl, urlsplit

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from casescout.domain.citations import CitationKey
from casescout.sources.budget import ApiBudget, Priority
from casescout.sources.cache import (
    TTL_CITATION_LOOKUP,
    TTL_CLUSTER,
    TTL_OPINION,
    TTL_OPINIONS_CITED,
    TTL_SEARCH,
    HttpCache,
)
from casescout.sources.errors import (
    BudgetExhausted,
    DisallowedRequest,
    InvalidTokenError,
    MissingTokenError,
    SourceError,
)
from casescout.sources.http import CL_HOST, Credential, HttpGateway, configure_logging
from casescout.sources.models import (
    CitationLookupResponse,
    CitationLookupResult,
    Cluster,
    Opinion,
    OpinionCitedEdge,
    OpinionsCitedPage,
    SearchHit,
    SearchPage,
)
from casescout.sources.remote_query import RemoteQuery

logger = logging.getLogger("casescout.sources.courtlistener")

BASE_URL = "https://www.courtlistener.com/api/rest/v4/"
_ORIGIN = f"https://{CL_HOST}"
_API_PATH_PREFIX = "/api/rest/v4/"
_PAGINATION_PARAMS = frozenset({"cursor", "page"})
_TOKEN = re.compile(r"[A-Za-z0-9]{20,64}")

LOOKUP_CHUNK = 250
MAX_LOOKUP_KEYS = 5000
MAX_OPINION_BYTES = 5_000_000
MAX_RESPONSE_BYTES = 1_000_000

# Prefer html_with_citations (it carries the citation anchors the graph parses); keep the rest slim.
DEFAULT_OPINION_FIELDS: tuple[str, ...] = (
    "id",
    "cluster_id",
    "cluster",
    "type",
    "author_id",
    "per_curiam",
    "download_url",
    "html_with_citations",
)
ALLOWED_OPINION_FIELDS: frozenset[str] = frozenset(
    {
        *DEFAULT_OPINION_FIELDS,
        "absolute_url",
        "plain_text",
        "html",
        "sha1",
        "page_count",
        "date_created",
        "date_modified",
        "joined_by_ids",
        "extracted_by_ocr",
        "ordering_key",
    }
)

M = TypeVar("M", bound=BaseModel)
T = TypeVar("T")


def _mdy(d: date) -> str:
    return d.strftime("%m/%d/%Y")


def _norm_citation(text: str) -> str:
    return re.sub(r"[\s.]", "", text).lower()


def _parse(model: type[M], response: httpx.Response) -> M:
    try:
        return model.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise SourceError(
            f"unexpected response shape from CourtListener ({model.__name__})"
        ) from exc


def _parse_lookup(response: httpx.Response) -> list[CitationLookupResult]:
    try:
        body = response.json()
        if not isinstance(body, list):
            raise ValueError("not a list")
        return [CitationLookupResult.model_validate(r) for r in body]
    except (ValueError, TypeError, ValidationError) as exc:
        raise SourceError("unexpected response shape from citation-lookup") from exc


@dataclass
class _LookupChunk:
    results: list[CitationLookupResult]
    unchecked: list[CitationKey]
    cacheable: bool


def _reconcile_lookup(response: httpx.Response, chunk: list[CitationKey]) -> _LookupChunk:
    results = _parse_lookup(response)
    submitted = {_norm_citation(str(key)): key for key in chunk}
    matched: dict[CitationKey, list[CitationLookupResult]] = {key: [] for key in chunk}
    exact = len(submitted) == len(chunk)
    conflicted: set[CitationKey] = set()
    for result in results:
        # Only the matched text identifies a submitted citation; an alias cannot establish a match.
        if _norm_citation(result.citation) not in submitted:
            exact = False
            continue
        candidates = {
            submitted[norm]
            for citation in (result.citation, *result.normalized_citations)
            if (norm := _norm_citation(citation)) in submitted
        }
        if len(candidates) != 1:
            exact = False
            conflicted.update(candidates)
            continue
        matched[candidates.pop()].append(result)
    unchecked = [
        key
        for key, rows in matched.items()
        if key in conflicted or len(rows) != 1 or not rows[0].is_definitive
    ]
    return _LookupChunk(results, unchecked, exact and not unchecked)


class CourtListenerClient:
    def __init__(
        self,
        gateway: HttpGateway,
        *,
        token: SecretStr | str | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        max_opinion_bytes: int = MAX_OPINION_BYTES,
    ) -> None:
        if not isinstance(gateway, HttpGateway):
            raise TypeError("a configured HttpGateway (with a budget) is required")
        self._gw = gateway
        self._token = SecretStr(token) if isinstance(token, str) else token
        self._max_bytes = max_response_bytes
        self._max_opinion_bytes = max_opinion_bytes

    @classmethod
    def create(
        cls,
        *,
        token: SecretStr | str | None,
        cache: HttpCache | None,
        budget: ApiBudget,
        priority: Priority | str = Priority.QUERY,
        transport: httpx.BaseTransport | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        max_opinion_bytes: int = MAX_OPINION_BYTES,
        **gateway_kwargs: Any,
    ) -> CourtListenerClient:
        gateway = HttpGateway(
            budget=budget, cache=cache, priority=priority, transport=transport, **gateway_kwargs
        )
        configure_logging()
        return cls(
            gateway,
            token=token,
            max_response_bytes=max_response_bytes,
            max_opinion_bytes=max_opinion_bytes,
        )

    def close(self) -> None:
        self._gw.close()

    def __repr__(self) -> str:  # never expose the token
        return f"CourtListenerClient(token={'set' if self._token else 'unset'})"

    # -- plumbing --------------------------------------------------------------------------

    def _credential(self) -> Credential:
        if self._token is None or not self._token.get_secret_value():
            raise MissingTokenError(
                "COURTLISTENER_API_TOKEN is not set; the CourtListener API rejects anonymous calls"
            )
        value = self._token.get_secret_value()
        if not _TOKEN.fullmatch(value):  # message deliberately omits the value
            raise InvalidTokenError(
                "COURTLISTENER_API_TOKEN is malformed (expected 20-64 letters/digits)"
            )
        return Credential(_ORIGIN, "Authorization", SecretStr(f"Token {value}"))

    def _get(
        self,
        url: str,
        params: dict[str, str] | None,
        ttl: timedelta,
        parse: Callable[[httpx.Response], T],
        *,
        max_bytes: int | None = None,
    ) -> T:
        return self._gw.request(
            "GET",
            url,
            params=params,
            credential=self._credential(),
            ttl=ttl,
            max_bytes=max_bytes or self._max_bytes,
            parse=parse,
        )

    def _follow(self, next_url: str, endpoint: str, original: dict[str, str]) -> str:
        """Accept an opaque cursor URL only if it is the same origin + endpoint and differs from
        the original request by pagination parameters alone."""
        parts = urlsplit(next_url)
        where = f"{parts.hostname}{parts.path}"
        if (
            parts.scheme != "https"
            or (parts.hostname or "").lower() != CL_HOST
            or parts.port not in (None, 443)
            or parts.username
            or parts.fragment
            or parts.path != _API_PATH_PREFIX + endpoint
        ):
            raise DisallowedRequest(f"refusing to follow 'next' URL: {where}")
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        names = [k for k, _ in pairs]
        if len(names) != len(set(names)):
            raise DisallowedRequest(f"refusing 'next' URL with duplicate parameters: {where}")
        extra = {k: v for k, v in pairs if k not in _PAGINATION_PARAMS}
        if extra != original:
            raise DisallowedRequest(f"refusing 'next' URL with altered parameters: {where}")
        return next_url

    def _pages(
        self,
        endpoint: str,
        params: dict[str, str],
        ttl: timedelta,
        model: type[M],
        max_pages: int,
        check: Callable[[M], None] | None = None,
    ) -> Iterator[M]:
        if max_pages < 1:
            raise ValueError("max_pages must be >= 1")

        def parse(response: httpx.Response) -> M:
            page = _parse(model, response)
            if check is not None:
                check(page)
            return page

        url: str = BASE_URL + endpoint
        query: dict[str, str] | None = params
        for number in range(1, max_pages + 1):
            page = self._get(url, query, ttl, parse)
            yield page
            next_url = getattr(page, "next", None)
            if not next_url:
                return
            if number == max_pages:
                logger.info("stopped paging %s at max_pages=%d", endpoint, max_pages)
                return
            url, query = self._follow(next_url, endpoint, params), None

    # -- search ----------------------------------------------------------------------------

    def search_pages(self, q: RemoteQuery, *, max_pages: int = 1) -> Iterator[SearchPage]:
        if not isinstance(q, RemoteQuery):
            raise TypeError("search() accepts only a RemoteQuery, never a raw string")
        if self._gw.priority is Priority.QUERY and q.kind == "seed":
            raise DisallowedRequest("operator seed queries require an ingest-priority client")
        params = {"type": "o", "q": q.render()}  # rendered + re-validated at the send boundary
        if q.courts:
            params["court"] = " ".join(q.courts)
        if q.filed_after:
            params["filed_after"] = _mdy(q.filed_after)
        if q.filed_before:
            params["filed_before"] = _mdy(q.filed_before)
        return self._pages("search/", params, TTL_SEARCH, SearchPage, max_pages)

    def search(self, q: RemoteQuery, *, max_pages: int = 1) -> list[SearchHit]:
        """Opinion search hits (20 per page), following ``next`` up to ``max_pages`` pages."""
        return [hit for page in self.search_pages(q, max_pages=max_pages) for hit in page.results]

    # -- single-resource fetches ------------------------------------------------------------

    def get_cluster(self, cluster_id: int) -> Cluster:
        cid = self._positive_id(cluster_id)

        def parse(response: httpx.Response) -> Cluster:
            cluster = _parse(Cluster, response)
            # The gateway validates the final route and caches it under the original request key.
            final_id = int(response.request.url.path.split("/")[-2])
            if cluster.id != final_id:
                raise SourceError("cluster response does not match the final URL's ID")
            return cluster

        return self._get(f"{BASE_URL}clusters/{cid}/", None, TTL_CLUSTER, parse)

    def get_opinion(self, opinion_id: int, *, fields: Sequence[str] | None = None) -> Opinion:
        """Fetch one opinion. ``fields`` must come from ``ALLOWED_OPINION_FIELDS``."""
        oid = self._positive_id(opinion_id)
        chosen = DEFAULT_OPINION_FIELDS if fields is None else tuple(dict.fromkeys(fields))
        if not chosen or not set(chosen) <= ALLOWED_OPINION_FIELDS:
            bad = sorted(set(chosen) - ALLOWED_OPINION_FIELDS)
            raise ValueError(f"unsupported opinion fields: {bad}" if bad else "no fields given")
        if "id" not in chosen:  # needed to verify the response matches the request
            chosen = ("id", *chosen)

        def parse(response: httpx.Response) -> Opinion:
            opinion = _parse(Opinion, response)
            if opinion.id != oid:
                raise SourceError("opinion response does not match the requested ID")
            return opinion

        return self._get(
            f"{BASE_URL}opinions/{oid}/",
            {"fields": ",".join(chosen)},
            TTL_OPINION,
            parse,
            max_bytes=self._max_opinion_bytes,
        )

    @staticmethod
    def _positive_id(value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("ID must be a positive integer")
        return value

    # -- citation graph ---------------------------------------------------------------------

    def opinions_cited(
        self,
        *,
        citing_opinion: int | None = None,
        cited_opinion: int | None = None,
        max_pages: int = 10,
    ) -> Iterator[OpinionCitedEdge]:
        """Iterate ``opinions-cited`` edges (20 per page) filtered by one or both endpoints."""
        if citing_opinion is None and cited_opinion is None:
            raise ValueError("give citing_opinion and/or cited_opinion")
        params: dict[str, str] = {}
        if citing_opinion is not None:
            params["citing_opinion"] = str(self._positive_id(citing_opinion))
        if cited_opinion is not None:
            params["cited_opinion"] = str(self._positive_id(cited_opinion))

        def check(page: OpinionsCitedPage) -> None:
            for edge in page.results:
                if citing_opinion is not None and edge.citing_opinion_id != citing_opinion:
                    raise SourceError("opinions-cited edge does not match the requested filter")
                if cited_opinion is not None and edge.cited_opinion_id != cited_opinion:
                    raise SourceError("opinions-cited edge does not match the requested filter")

        for page in self._pages(
            "opinions-cited/", params, TTL_OPINIONS_CITED, OpinionsCitedPage, max_pages, check
        ):
            yield from page.results

    # -- citation lookup --------------------------------------------------------------------

    @staticmethod
    def _validate_keys(keys: Sequence[CitationKey]) -> list[CitationKey]:
        """Validate the whole batch before any request: only well-formed ``CitationKey``s."""
        if isinstance(keys, (str, bytes)) or not isinstance(keys, (list, tuple)):
            raise TypeError("citation_lookup() takes a list of CitationKey")
        if len(keys) > MAX_LOOKUP_KEYS:
            raise ValueError(f"too many citations (max {MAX_LOOKUP_KEYS})")
        clean: list[CitationKey] = []
        for key in keys:
            if not isinstance(key, CitationKey):
                raise TypeError("citation_lookup() takes only CitationKey instances")
            # model_construct() skips validation; re-validate so prose can never get through.
            clean.append(CitationKey(volume=key.volume, reporter=key.reporter, page=key.page))
        return list(dict.fromkeys(clean))

    def citation_lookup(self, keys: Sequence[CitationKey]) -> CitationLookupResponse:
        """Verify reporter citations (chunked; each chunk <= min(250, citations/minute)).

        Never raises for throttling: if the server (HTTP 429 ``wait_until``/``wait_util``) or the
        local budget stops us, the response lists the keys left unchecked and, only when someone
        told us when, ``rate_limited_until``. A per-citation 429 inside a 200 also leaves that key
        unchecked. Callers treat unchecked keys as UNCHECKED.
        """
        batch = self._validate_keys(keys)
        if not batch:
            return CitationLookupResponse()
        credential = self._credential()
        size = max(1, min(LOOKUP_CHUNK, self._gw.budget.limits.lookup_per_minute))
        results: list[CitationLookupResult] = []
        unchecked: list[CitationKey] = []
        until = None
        for start in range(0, len(batch), size):
            chunk = batch[start : start + size]
            try:
                chunk_results = self._gw.request(
                    "POST",
                    f"{BASE_URL}citation-lookup/",
                    data={"text": "\n".join(str(k) for k in chunk)},
                    credential=credential,
                    ttl=TTL_CITATION_LOOKUP,
                    max_bytes=self._max_bytes,
                    parse=partial(_reconcile_lookup, chunk=chunk),
                    cacheable=lambda result: result.cacheable,
                )
            except BudgetExhausted as exc:
                unchecked.extend(batch[start:])
                until = exc.wait_until
                break
            results.extend(chunk_results.results)
            unchecked.extend(chunk_results.unchecked)
        return CitationLookupResponse(
            results=results, unchecked_keys=unchecked, rate_limited_until=until
        )


__all__ = [
    "ALLOWED_OPINION_FIELDS",
    "BASE_URL",
    "DEFAULT_OPINION_FIELDS",
    "LOOKUP_CHUNK",
    "CourtListenerClient",
]
