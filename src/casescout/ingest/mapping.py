"""CourtListener DTOs to domain models (``Case``), plus the ingest scope rules.

Search hits carry the court id, filing date, citations and status for a cluster, so they are the
free metadata source (§2.1); a ``Cluster`` (the paid ``/clusters/`` endpoint) has no court id and
needs one passed in.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, date, datetime

from casescout.domain import (
    REPORTERS,
    Case,
    Citation,
    CitationStatus,
    PrecedentialStatus,
    get_courts,
)
from casescout.sources.models import Cluster, SearchHit

_CITE = re.compile(r"^\s*(\d{1,5})\s+(.+?)\s+(\d{1,5})\s*$")
_DISTRICT_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}
_DISTRICT = re.compile(r"\b(first|second|third|fourth|fifth|sixth)\s+district\b", re.IGNORECASE)
_PRECEDENTIAL = {status.value.lower(): status for status in PrecedentialStatus}


def parse_precedential(value: str | None) -> PrecedentialStatus:
    """CourtListener status string to the enum; ``None`` and anything unrecognized is UNKNOWN."""
    if not value:
        return PrecedentialStatus.UNKNOWN
    return _PRECEDENTIAL.get(value.strip().lower(), PrecedentialStatus.UNKNOWN)


def parse_citation(text: str, cluster_id: int) -> Citation | None:
    """``"590 So. 2d 1"`` to a ``Citation`` for this cluster; ``None`` for an unknown reporter.

    The citation came from this very cluster, so it resolves to the cluster we store
    (``VERIFIED_LOCAL``). Only reporters in the domain registry are kept.
    """
    m = _CITE.match(text)
    if not m:
        return None
    volume, reporter, page = m.groups()
    reporter = " ".join(reporter.split())
    if reporter not in REPORTERS:
        return None
    return Citation(
        volume=volume,
        reporter=reporter,
        page=page,
        cluster_id=cluster_id,
        status=CitationStatus.VERIFIED_LOCAL,
    )


def parse_fl_district(court_id: str, court_name: str | None) -> int | None:
    """DCA district (1-6) from a court name like "... Third District"; ``None`` when unknown."""
    if court_id != "fladistctapp" or not court_name:
        return None
    m = _DISTRICT.search(court_name)
    return _DISTRICT_WORDS[m.group(1).lower()] if m else None


# R4: heuristic, needs tuning against real fixtures. CourtListener's court name for
# ``fladistctapp`` does not say which district, so the caption of the opinion is the only
# in-corpus evidence ("IN THE DISTRICT COURT OF APPEAL OF THE STATE OF FLORIDA, THIRD DISTRICT").
CAPTION_CHARS = 800
_CAPTION_WORD = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth)\s+district\b|\b([1-6])(?:st|nd|rd|th)\s+dca\b",
    re.IGNORECASE,
)


def parse_dca_caption(text: str) -> int | None:
    """DCA district (1-6) named in the first lines of a normalized opinion, else ``None``.

    Fails to unknown: no mention, or mentions of more than one district (e.g. a caption that
    cites a sister district), give ``None`` rather than a guess.
    """
    found: set[int] = set()
    for m in _CAPTION_WORD.finditer(text[:CAPTION_CHARS]):
        found.add(_DISTRICT_WORDS[m.group(1).lower()] if m.group(1) else int(m.group(2)))
    return found.pop() if len(found) == 1 else None


def caption_district(court_id: str, texts: Sequence[str]) -> int | None:
    """District from the captions of a cluster's writings; they must agree (else unknown)."""
    if court_id != "fladistctapp":
        return None
    districts = {d for t in texts if (d := parse_dca_caption(t)) is not None}
    return districts.pop() if len(districts) == 1 else None


def scope_problem(court_id: str | None, date_filed: date | None) -> str | None:
    """Why a cluster must not be stored, or ``None`` if it is in scope (§1, §6.1, R10).

    Enforces the court allowlist and the registry's ``filed_before`` cutoff (ca5: before
    1981-10-01) at ingest, independent of what the search query asked for.
    """
    court = get_courts().get(court_id or "")
    if court is None:
        return f"court {court_id!r} is out of scope"
    if date_filed is None:
        return "no filing date"
    if court.filed_before is not None and date_filed >= court.filed_before:
        return f"{court.id} opinions filed on or after {court.filed_before} are out of scope"
    return None


def _dedupe(cites: list[Citation]) -> list[Citation]:
    seen: dict[tuple[str, str, str], Citation] = {}
    for cite in cites:
        seen.setdefault((cite.volume, cite.reporter, cite.page), cite)
    return list(seen.values())


def case_from_hit(
    hit: SearchHit,
    *,
    opinion_ids: list[int],
    fetched_at: datetime | None = None,
    fl_district: int | None = None,
) -> Case:
    """Build a ``Case`` from a search hit. Call ``scope_problem`` first; raises on a bad hit.

    ``fl_district`` is a fallback (e.g. from the opinion caption) used when the hit's court name
    does not say which DCA district it is.
    """
    problem = scope_problem(hit.court_id, hit.date_filed)
    name = (hit.case_name or hit.case_name_full or "").strip()
    if problem or not name or hit.court_id is None or hit.date_filed is None:
        raise ValueError(problem or "cluster has no case name")
    return Case(
        cluster_id=hit.cluster_id,
        case_name=name,
        citations=_dedupe(
            [c for text in hit.citation if (c := parse_citation(text, hit.cluster_id))]
        ),
        court_id=hit.court_id,
        date_filed=hit.date_filed,
        precedential_status=parse_precedential(hit.status),
        cite_count=max(0, hit.cite_count or 0),
        fl_district=parse_fl_district(hit.court_id, hit.court) or fl_district,
        opinion_ids=opinion_ids,
        fetched_at=fetched_at or datetime.now(UTC),
    )


def case_from_cluster(
    cluster: Cluster,
    *,
    court_id: str,
    court_name: str | None = None,
    opinion_ids: list[int] | None = None,
    fetched_at: datetime | None = None,
) -> Case:
    """Build a ``Case`` from a ``/clusters/`` record (which lacks the court, so it is passed in)."""
    problem = scope_problem(court_id, cluster.date_filed)
    name = (cluster.case_name or cluster.case_name_full or "").strip()
    if problem or not name or cluster.date_filed is None:
        raise ValueError(problem or "cluster has no case name")
    cites = []
    for c in cluster.citations:
        if c.volume is not None and c.reporter and c.page:
            cite = parse_citation(f"{c.volume} {c.reporter} {c.page}", cluster.id)
            if cite:
                cites.append(cite)
    return Case(
        cluster_id=cluster.id,
        case_name=name,
        citations=_dedupe(cites),
        court_id=court_id,
        date_filed=cluster.date_filed,
        precedential_status=parse_precedential(cluster.precedential_status),
        cite_count=max(0, cluster.citation_count or 0),
        fl_district=parse_fl_district(court_id, court_name),
        opinion_ids=opinion_ids if opinion_ids is not None else cluster.sub_opinion_ids,
        fetched_at=fetched_at or datetime.now(UTC),
    )
