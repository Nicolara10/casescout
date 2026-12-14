"""A small seeded world + scripted fakes for the Step 13 agent tests (no network, no key, no ML)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from casescout.agent import BudgetLimits, ResearchAgent
from casescout.analysis.verify import CitationResolution  # noqa: F401  (re-export for tests)
from casescout.domain import Case, CitationKey
from casescout.domain.normalize import normalize_opinion_text
from casescout.graph import CitationGraph, GoodLawChecker, build_local_edges
from casescout.ingest.attribution import attributable_spans
from casescout.llm import FakeProvider
from casescout.retrieval import HybridRetriever
from casescout.sources.govinfo import USC_PARSER
from casescout.sources.models import (
    CitationLookupResponse,
    CitationLookupResult,
    Cluster,
    UscSection,
)
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore, chunk_metadata
from ingest_helpers import make_case, make_chunk, make_opinion, verified

ISSUE_PLAN: dict[str, Any] = {
    "law_type": "FEDERAL",
    "forum": {"system": "FEDERAL", "level": "APPELLATE"},
    "user_side": "PLAINTIFF",
    "area_terms": ["qualified_immunity"],
    "local_queries": ["officer qualified immunity excessive force", "clearly established right"],
    "statute_hints": ["42 U.S.C. § 1983"],
}
SITUATION = "ZQX-CANARY-7731: my client Jane Roe was hit by an officer; I represent the plaintiff."
RATIONALE = "LLM-RATIONALE-SECRET-42"
TERM = "qualified immunity excessive force officer arrest"

# cluster -> (court, stance, relevance, quote, extra sentence)
QUOTES = {
    1: "The officer is not entitled to qualified immunity for excessive force during the arrest.",
    2: "A clearly established right was violated by the officer's excessive force in the arrest.",
    3: "The officer is entitled to qualified immunity because no clearly established right applied.",
    4: "Qualified immunity shields the officer from the excessive force claim in this arrest.",
    5: "Qualified immunity and excessive force were mentioned but the court takes no side here.",
}
STANCES = {
    1: "SUPPORTS_USER",
    2: "SUPPORTS_USER",
    3: "SUPPORTS_OPPONENT",
    4: "SUPPORTS_OPPONENT",
    5: "NEUTRAL",
}
COURTS = {1: "scotus", 2: "ca11", 3: "ca11", 4: "scotus", 5: "ca11"}
UNSTORED_CITE = ("999", "F.3d", "1234")  # cited by case 1, not in the corpus
FETCHED_CLUSTER = 77


def quote_for(cluster_id: int) -> str:
    return QUOTES.get(
        cluster_id,
        f"Qualified immunity review number {cluster_id}: the officer's excessive force in the "
        "arrest was reviewed here.",
    )


def stance_for(cluster_id: int) -> str:
    return STANCES.get(cluster_id, "SUPPORTS_USER" if cluster_id % 2 else "SUPPORTS_OPPONENT")


def opinion_text(cluster_id: int) -> str:
    extra = ""
    if cluster_id == 1:
        extra = (
            "\n\nSee also 42 U.S.C. § 1983 and Smith v. Jones, 999 F.3d 1234 (11th Cir. 2000). "
            "Compare Case Two, 100 F.3d 200, which we follow."
        )
    return normalize_opinion_text(f"{quote_for(cluster_id)}\n\nPER CURIAM. {TERM}.{extra}")


def make_world(store: MetadataStore, vectors, embedder, *, clusters=(1, 2, 3, 4, 5)) -> None:
    for cid in clusters:
        text = opinion_text(cid)
        case = make_case(
            cid,
            court_id=COURTS.get(cid, "ca11"),
            date_filed=date(2005, 1, cid % 28 + 1),
            name=f"Case {cid} v. State",
            opinion_ids=[cid * 10],
            citations=[verified(str(100 + 0), "F.3d", str(200 if cid == 2 else 300 + cid), cid)],
        )
        opinion = make_opinion(cid * 10, cid, text, "020lead", attributable_spans("020lead", text))
        chunk = make_chunk(cid * 10, cid, 0, text)
        store.upsert_case(case)
        store.upsert_opinion(opinion)
        store.upsert_chunks(cid * 10, [chunk])
        vectors.add(
            [chunk.chunk_id],
            embedder.embed_documents([chunk.text]),
            [chunk_metadata(case, opinion, chunk)],
            [chunk.text],
        )
    build_local_edges(store)


def cluster_of_chunk(user: str) -> int | None:
    import re

    m = re.search(r'<chunk id="(\d+):(\d+)">', user)
    return int(m.group(1)) // 10 if m else None


def scripted_responder(
    *,
    plan: dict | None = None,
    stances: dict[int, str] | None = None,
    quotes: dict[int, str] | None = None,
    relevance: float = 0.9,
    on_stance: Callable[[int], None] | None = None,
    override: Callable[[str, str, type], Any] | None = None,
):
    plan = plan or ISSUE_PLAN

    def respond(system: str, user: str, schema: type):
        if override is not None:
            got = override(system, user, schema)
            if got is not None:
                return got
        if schema.__name__ == "IssueExtraction":
            return dict(plan)
        cid = cluster_of_chunk(user)
        assert cid is not None, "classify payload without a chunk"
        if on_stance:
            on_stance(cid)
        return {
            "stance": (stances or {}).get(cid) or stance_for(cid),
            "relevance": relevance,
            "confidence": 0.8,
            "chunk_id": f"{cid * 10}:0",
            "quote": (quotes or {}).get(cid) or quote_for(cid),
            "rationale": RATIONALE,
        }

    return respond


class FakeGovinfo:
    def __init__(self, sections: dict[tuple[int, str], UscSection | None] | None = None):
        self.sections = sections if sections is not None else {(42, "1983"): usc(42, "1983")}
        self.calls: list[tuple[int, str]] = []
        self.raises: Exception | None = None

    def get_usc_section(self, title: int, section: str, *, include_notes: bool = True):
        self.calls.append((title, section))
        if self.raises is not None:
            raise self.raises
        return self.sections.get((title, section))


def usc(
    title: int, section: str, text: str = "Every person who, under color of law..."
) -> UscSection:
    return UscSection(
        title=title,
        section=section,
        heading=f"Section {section}",
        text=text,
        edition_year=2024,
        current_through=date(2025, 1, 3),
        source_url=f"https://www.govinfo.gov/content/pkg/USCODE-2024-title{title}/html/x.htm",
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
        parser=USC_PARSER,  # what ``parse_usc_section`` stamps on a section it accepted
    )


class FakeLookup:
    """Citation Lookup: ``found`` maps CitationKey -> cluster id (200). Records every call."""

    def __init__(
        self, found: dict[CitationKey, int] | None = None, raises: Exception | None = None
    ):
        self.found = (
            found
            if found is not None
            else {CitationKey(volume="999", reporter="F.3d", page="1234"): FETCHED_CLUSTER}
        )
        self.raises = raises
        self.calls: list[list[CitationKey]] = []

    def citation_lookup(self, keys):
        self.calls.append(list(keys))
        if self.raises is not None:
            raise self.raises
        results = []
        for key in keys:
            if key in self.found:
                results.append(
                    CitationLookupResult(
                        citation=str(key),
                        normalized_citations=[str(key)],
                        status=200,
                        clusters=[Cluster(id=self.found[key])],
                    )
                )
            else:
                results.append(
                    CitationLookupResult(
                        citation=str(key), normalized_citations=[str(key)], status=404
                    )
                )
        return CitationLookupResponse(results=results, unchecked_keys=[])


class FakeFetcher:
    """Stores a real-looking case for a confirmed cluster id (what the composition root's fetcher
    does with the ingest code)."""

    def __init__(self, store: MetadataStore, *, court_id: str = "ca11", cost: int = 2):
        self.store = store
        self.court_id = court_id
        self.cost = cost
        self.calls: list[int] = []

    def fetch_and_store(self, cluster_id: int, charge) -> Case | None:
        self.calls.append(cluster_id)
        for _ in range(self.cost):
            if not charge():
                return None
        text = normalize_opinion_text(
            "Smith v. Jones held that officers must respect clearly established rights."
        )
        case = make_case(
            cluster_id,
            court_id=self.court_id,
            date_filed=date(2000, 5, 5),
            name="Smith v. Jones",
            opinion_ids=[cluster_id * 10],
            citations=[verified("999", "F.3d", "1234", cluster_id)],
        )
        self.store.upsert_case(case)
        self.store.upsert_opinion(
            make_opinion(
                cluster_id * 10, cluster_id, text, "020lead", attributable_spans("020lead", text)
            )
        )
        return case


@dataclass
class World:
    store: MetadataStore
    vectors: InMemoryVectorStore
    embedder: HashingEmbedder
    provider: FakeProvider
    lookup: FakeLookup
    govinfo: FakeGovinfo
    fetcher: FakeFetcher
    agent: ResearchAgent
    clock: Clock
    remote_searches: list = field(default_factory=list)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def build(
    tmp_path,
    *,
    provider: FakeProvider | None = None,
    limits: BudgetLimits | None = None,
    clusters=(1, 2, 3, 4, 5),
    lookup: FakeLookup | None = None,
    with_lookup: bool = True,
    with_statutes: bool = True,
    remote=None,
    neg_search=None,
    lookup_client=None,
    **agent_kwargs,
) -> World:
    store = MetadataStore(tmp_path / "meta.sqlite3")
    vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
    make_world(store, vectors, embedder, clusters=clusters)
    provider = provider or FakeProvider(responder=scripted_responder())
    lookup = lookup or FakeLookup()
    govinfo = FakeGovinfo()
    fetcher = FakeFetcher(store)
    clock = Clock()
    retriever = HybridRetriever(store, vectors, embedder, remote, strict=True)
    agent = ResearchAgent(
        provider=provider,
        retriever=retriever,
        graph=CitationGraph.from_store(store),
        good_law=GoodLawChecker(store, neg_search),
        store=store,
        lookup=(lookup_client or lookup) if with_lookup else None,
        fetcher=fetcher if with_lookup else None,
        statutes=govinfo if with_statutes else None,
        limits=limits,
        clock=clock,
        **agent_kwargs,
    )
    return World(store, vectors, embedder, provider, lookup, govinfo, fetcher, agent, clock)


class ConcurrencyProbe:
    """Records the peak number of classify calls running at once."""

    def __init__(self, hold: float = 0.02) -> None:
        self.hold = hold
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, _cid: int) -> None:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.hold)
        with self.lock:
            self.active -= 1


def walk_strings(value: Any, path: str = "") -> list[tuple[str, str]]:
    """Every string leaf of a JSON-able dump with its path."""
    out: list[tuple[str, str]] = []
    if isinstance(value, str):
        out.append((path, value))
    elif isinstance(value, dict):
        for k, v in value.items():
            out.extend(walk_strings(v, f"{path}.{k}"))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out.extend(walk_strings(v, f"{path}[{i}]"))
    return out
