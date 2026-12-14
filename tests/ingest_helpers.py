"""Synthetic corpus and a fake CourtListener client for the ingest/store tests (no network)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime

from casescout.domain import (
    Case,
    Chunk,
    Citation,
    CitationStatus,
    Opinion,
    PrecedentialStatus,
    Span,
)
from casescout.sources import BudgetExhausted, NotFound, RemoteQuery
from casescout.sources.models import Opinion as OpinionDTO
from casescout.sources.models import SearchHit, SearchOpinion, SearchPage

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def make_case(
    cluster_id: int = 1,
    *,
    court_id: str = "ca11",
    date_filed: date = date(2001, 2, 3),
    name: str = "Example v. Sample",
    status: PrecedentialStatus = PrecedentialStatus.PUBLISHED,
    fl_district: int | None = None,
    opinion_ids: list[int] | None = None,
    citations: list[Citation] | None = None,
) -> Case:
    return Case(
        cluster_id=cluster_id,
        case_name=name,
        citations=citations or [],
        court_id=court_id,
        date_filed=date_filed,
        precedential_status=status,
        cite_count=3,
        fl_district=fl_district,
        opinion_ids=opinion_ids or [],
        fetched_at=NOW,
    )


def make_opinion(
    opinion_id: int, cluster_id: int, text: str, type_: str = "020lead", spans=None
) -> Opinion:
    """``spans=None`` mirrors ingest for a court-typed record (the whole text is attributable);
    pass ``spans=()`` for an explicitly non-attributable record."""
    if spans is None:
        spans = (
            [Span(char_start=0, char_end=len(text))]
            if type_ in ("020lead", "015unamimous", "025plurality") and text
            else []
        )
    return Opinion(
        opinion_id=opinion_id,
        cluster_id=cluster_id,
        type=type_,
        text=text,
        attributable_spans=list(spans),
    )


def make_chunk(opinion_id: int, cluster_id: int, n: int, text: str, start: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{opinion_id}:{n}",
        opinion_id=opinion_id,
        cluster_id=cluster_id,
        text=text,
        char_start=start,
        char_end=start + len(text),
        attributable=True,
    )


def verified(volume: str, reporter: str, page: str, cluster_id: int) -> Citation:
    return Citation(
        volume=volume,
        reporter=reporter,
        page=page,
        cluster_id=cluster_id,
        status=CitationStatus.VERIFIED_LOCAL,
    )


# -- the fake CourtListener ----------------------------------------------------------------


def make_hit(
    cluster_id: int,
    *,
    court_id: str = "ca11",
    court: str | None = None,
    date_filed: date | None = date(2001, 2, 3),
    name: str | None = "Example v. Sample",
    status: str | None = "Published",
    opinion_ids: tuple[int, ...] = (),
    citation: tuple[str, ...] = (),
    cite_count: int | None = 4,
) -> SearchHit:
    return SearchHit(
        cluster_id=cluster_id,
        caseName=name,
        court_id=court_id,
        court=court,
        dateFiled=date_filed,
        citation=list(citation),
        citeCount=cite_count,
        status=status,
        opinions=[SearchOpinion(id=i) for i in opinion_ids],
    )


def opinion_dto(
    opinion_id: int, cluster_id: int, html: str | None, type_: str | None = "020lead"
) -> OpinionDTO:
    return OpinionDTO(id=opinion_id, cluster_id=cluster_id, type=type_, html_with_citations=html)


def paragraphs(*texts: str) -> str:
    return "".join(f"<p>{t}</p>" for t in texts)


class FakeCourtListener:
    """Records every call. ``max_calls`` simulates the API budget running out."""

    def __init__(
        self,
        hits: list[SearchHit],
        opinions: dict[int, OpinionDTO],
        *,
        max_calls: int | None = None,
    ) -> None:
        self.hits = hits
        self.opinions = opinions
        self.max_calls = max_calls
        self.calls = 0
        self.queries: list[RemoteQuery] = []
        self.fetched: list[int] = []

    def _spend(self) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExhausted("daily ingest budget used up", window="day")
        self.calls += 1

    def search_pages(self, q: RemoteQuery, *, max_pages: int = 1) -> Iterator[SearchPage]:
        self._spend()
        self.queries.append(q)
        # Deliberately ignores q.courts / q.filed_before: ingest must enforce scope itself.
        yield SearchPage(results=list(self.hits))

    def get_opinion(self, opinion_id: int) -> OpinionDTO:
        self._spend()
        self.fetched.append(opinion_id)
        try:
            return self.opinions[opinion_id]
        except KeyError:
            raise NotFound(f"opinion {opinion_id}") from None
