"""A seeded world for the Step 16 baseline / compare tests: the Step 13 agent world plus three extra
stored cases (a dissent-only passage, an out-of-jurisdiction Florida case, and filler to exceed
top-10), and a scripted baseline answer. No network, no key, no ML."""

from __future__ import annotations

from datetime import date

from agent_helpers import ISSUE_PLAN, TERM, World, build, quote_for, scripted_responder
from casescout.domain import Span
from casescout.domain.normalize import normalize_opinion_text
from casescout.evals import BaselineRAG
from casescout.llm import FakeProvider
from casescout.store import chunk_metadata
from ingest_helpers import make_case, make_chunk, make_opinion, verified

CANARY = "BASELINE-CANARY-9042"

MAJORITY_SENTENCE = "The panel holds that the arrest was reasonable under the Fourth Amendment."
DISSENT_SENTENCE = (
    "Respectfully, I would hold that the arrest was plainly unreasonable and unlawful."
)
FLORIDA_QUOTE = (
    "The Florida court holds that sovereign immunity does not bar this negligence claim."
)

DISSENT_CLUSTER = 6
FLORIDA_CLUSTER = 7
FILLER_FIRST = 8  # filler clusters 8..14 so the corpus holds 14 cases / chunks


def _add(world: World, case, opinion) -> None:
    chunk = make_chunk(opinion.opinion_id, case.cluster_id, 0, opinion.text)
    world.store.upsert_case(case)
    world.store.upsert_opinion(opinion)
    world.store.upsert_chunks(opinion.opinion_id, [chunk])
    world.vectors.add(
        [chunk.chunk_id],
        world.embedder.embed_documents([chunk.text]),
        [chunk_metadata(case, opinion, chunk)],
        [chunk.text],
    )


def seed_extras(world: World, *, filler: int = 7) -> None:
    # Cluster 6: a combined opinion; only the first part is the court's own writing.
    text = normalize_opinion_text(f"{MAJORITY_SENTENCE}\n\n{TERM}.\n\nDISSENT. {DISSENT_SENTENCE}")
    majority_end = text.index("DISSENT.")
    _add(
        world,
        make_case(
            DISSENT_CLUSTER,
            court_id="ca11",
            date_filed=date(2006, 3, 4),
            name="Case 6 v. State",
            opinion_ids=[60],
            citations=[verified("100", "F.3d", "306", DISSENT_CLUSTER)],
        ),
        make_opinion(
            60, DISSENT_CLUSTER, text, "010combined", [Span(char_start=0, char_end=majority_end)]
        ),
    )
    # Cluster 7: a real, verifiable Florida Supreme Court case (outside a FEDERAL matter's courts).
    ftext = normalize_opinion_text(f"{FLORIDA_QUOTE}\n\n{TERM}.")
    _add(
        world,
        make_case(
            FLORIDA_CLUSTER,
            court_id="fla",
            date_filed=date(2004, 6, 7),
            name="Case 7 v. State",
            opinion_ids=[70],
            citations=[verified("200", "So. 2d", "407", FLORIDA_CLUSTER)],
        ),
        make_opinion(
            70, FLORIDA_CLUSTER, ftext, "020lead", [Span(char_start=0, char_end=len(ftext))]
        ),
    )
    for n in range(filler):
        cid = FILLER_FIRST + n
        t = normalize_opinion_text(f"Filler opinion {cid} on {TERM} reviewed here.")
        _add(
            world,
            make_case(
                cid,
                court_id="ca11",
                date_filed=date(2003, 1, 1 + n),
                name=f"Case {cid} v. State",
                opinion_ids=[cid * 10],
                citations=[verified("100", "F.3d", str(300 + cid), cid)],
            ),
            make_opinion(cid * 10, cid, t, "020lead", [Span(char_start=0, char_end=len(t))]),
        )


def item(name: str, cite: str, quote: str, stance: str = "supporting") -> dict:
    return {
        "case_name": name,
        "citation": cite,
        "quoted_passage": quote,
        "claimed_stance": stance,
    }


def mixed_items() -> list[dict]:
    """(a) verified; (b) nonexistent cite; (c) altered quote of a real case; (d) dissent-only quote;
    (e) real, verified Florida case (out of jurisdiction for the FEDERAL matter)."""
    return [
        item("Case 1 v. State", "100 F.3d 301", quote_for(1)),
        item(
            f"{CANARY} v. Nobody",
            f"{CANARY[-4:]} F.3d 9999",
            f"{CANARY} says nothing real here, at all.",
        ),
        item(
            "Case 2 v. State",
            "100 F.3d 200",
            quote_for(2).replace("clearly established", f"{CANARY} established"),
        ),
        item("Case 6 v. State", "100 F.3d 306", DISSENT_SENTENCE, "opposing"),
        item("Case 7 v. State", "200 So. 2d 407", FLORIDA_QUOTE, "opposing"),
    ]


def baseline_responder(items: list[dict] | None = None):
    payload = {"items": mixed_items() if items is None else items}

    def override(_system, _user, schema):
        return payload if schema.__name__ == "BaselineOutput" else None

    return scripted_responder(override=override)


def build_world(tmp_path, items: list[dict] | None = None, **kwargs) -> World:
    provider = FakeProvider(responder=baseline_responder(items), max_retries=0)
    world = build(tmp_path, provider=provider, **kwargs)
    seed_extras(world)
    return world


def make_baseline(world: World, **kwargs) -> BaselineRAG:
    return BaselineRAG(world.store, world.vectors, world.embedder, world.provider, **kwargs)


__all__ = ["ISSUE_PLAN", "TERM"]
