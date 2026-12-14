"""Step 18c (audit H2): a dissent is never shown as the court's holding. No key, no network.

Covers: the whole-span scan (punctuation-adjacent cues), typed per-writing classification, combined
records that are NEVER authority, syllabus stripping, plurality withheld, the single read gate
(version + tier, AST-guarded), the stance cache re-verify on READ, good-law confined to ONE
attributable span, completeness UNKNOWN when unproven, the offline ``reattribute`` command, the
end-to-end poisoning test, and the eval harness's zero-dissent gate.
"""

from __future__ import annotations

import ast
import json
import socket
import time
from datetime import date
from pathlib import Path

import pytest

import casescout
from agent_helpers import SITUATION, TERM, build, scripted_responder
from casescout.agent import ResearchRequest
from casescout.agent.budget import BudgetLedger, BudgetLimits
from casescout.agent.classify import StanceStage
from casescout.analysis.quotes import verify_span
from casescout.config import Settings
from casescout.domain import (
    ATTRIBUTION_VERSION,
    DEFAULT_POLICY,
    NOTICE_TEMPLATES,
    AttributionOutcome,
    AttributionPolicy,
    Chunk,
    Completeness,
    GoodLawStatus,
    NoticeCode,
    Opinion,
    SourceSpan,
    Span,
    Stance,
    StanceResult,
    WritingBasis,
    eligible_spans,
)
from casescout.domain.normalize import normalize_opinion_text
from casescout.evals import attribution as gate_module
from casescout.evals.attribution import ADVERSARIAL, GateCase, fuzz_cases, run_attribution_gate
from casescout.graph import FakeNegativeTreatmentSearch, GoodLawChecker
from casescout.ingest import Writing, attribute_writings, html_to_text, run_reattribute
from casescout.ingest.attribution import attribute_record, find_separate_writing
from casescout.ingest.fetch import fetch_and_store_cluster
from casescout.llm import FakeProvider
from casescout.sources.models import Cluster
from casescout.store import Edge, HashingEmbedder, InMemoryVectorStore, MetadataStore
from ingest_helpers import make_case, make_chunk, make_opinion, opinion_dto, paragraphs, verified

MAJ = "We hold that the officer was entitled to qualified immunity on this record."
MAJ2 = "The judgment of the district court is therefore affirmed in all respects."
DIS = "I would reverse because the plaintiff plainly stated a claim for excessive force."
DIS2 = "The majority misreads the controlling precedent and leaves the plaintiff without a remedy."
CON = "I write separately to explain why the standard of review should be different here."
SYL = "Held: the statute is valid, and the judgment below is affirmed on that ground alone."


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as s:
        yield s


def displayable(opinion: Opinion) -> list[str]:
    return [opinion.text[s.char_start : s.char_end] for s in eligible_spans(opinion)]


def opinion_from(oid: int, type_: str, text: str) -> Opinion:
    result = attribute_record(type_, text)
    return Opinion(
        opinion_id=oid,
        cluster_id=1,
        type=type_,
        text=text,
        attributable_spans=result.spans,
        attribution_version=ATTRIBUTION_VERSION,
        writing_basis=result.basis,
        attribution_outcome=result.outcome,
    )


def chunk_of(opinion: Opinion) -> Chunk:
    return Chunk(
        chunk_id=f"{opinion.opinion_id}:0",
        opinion_id=opinion.opinion_id,
        cluster_id=opinion.cluster_id,
        text=opinion.text,
        char_start=0,
        char_end=len(opinion.text),
        attributable=True,
    )


# -- BLOCKER 1: a combined / unknown / incomplete record is NEVER authority -------------------------

EMBEDDED = html_to_text(
    f"<p>PER CURIAM.</p><p>{MAJ} {MAJ2}<br>Smith, J., Dissenting.<br>{DIS} {DIS2}</p>"
    f"<p>JONES, J., concurring.</p><p>{CON}</p>"
)
# GPT's blob: a dissent in a form the cue grammar does NOT recognise, then a RECOGNISED concurrence
# heading. The old heuristic ended the "court" span at the concurrence and certified the dissent.
MISSED_DISSENT_BLOB = html_to_text(
    f"<p>PER CURIAM.</p><p>{MAJ}</p><p>Dissent of the third panel member follows. {DIS} {DIS2}</p>"
    f"<p>JONES, J., concurring.</p><p>{CON}</p>"
)
COMBINED_CLEAN = html_to_text(
    f"<p>PER CURIAM.</p><p>{MAJ}</p><p>BELL, J., dissenting.</p><p>{DIS}</p>"
)


@pytest.mark.parametrize("text", [EMBEDDED, MISSED_DISSENT_BLOB, COMBINED_CLEAN])
@pytest.mark.parametrize("type_", ["010combined", "unrecognized"])
def test_a_sole_combined_record_is_never_authority(text, type_):
    result = attribute_record(type_, text)
    assert result.spans == [] and result.basis is None
    op = opinion_from(10, type_, text)
    assert eligible_spans(op) == [] and displayable(op) == []
    for quote in (MAJ, DIS, DIS2, CON):  # not even the court's own sentence is displayable
        assert verify_span(1, chunk_of(op), op, quote) is None


def test_the_removed_opt_in_cannot_re_enable_a_combined_span(monkeypatch):
    monkeypatch.setenv("CASESCOUT_ALLOW_HEURISTIC_COMBINED_ATTRIBUTION", "true")
    assert not hasattr(Settings(_env_file=None), "allow_heuristic_combined_attribution")
    assert not hasattr(AttributionPolicy(), "allow_heuristic_split")
    with pytest.raises(TypeError):
        attribute_record("010combined", MISSED_DISSENT_BLOB, allow_heuristic_split=True)  # type: ignore[call-arg]
    assert attribute_record("010combined", MISSED_DISSENT_BLOB).spans == []


def test_a_forged_combined_row_with_spans_and_any_tier_still_yields_nothing():
    for basis in (None, WritingBasis.TYPED_BY_SOURCE):
        forged = Opinion(
            opinion_id=10,
            cluster_id=1,
            type="010combined",
            text=MISSED_DISSENT_BLOB,
            attributable_spans=[Span(char_start=0, char_end=len(MISSED_DISSENT_BLOB))],
            attribution_version=ATTRIBUTION_VERSION,
            writing_basis=basis,
        )
        assert eligible_spans(forged) == []
        assert verify_span(1, chunk_of(forged), forged, DIS) is None


def test_combined_outcomes_record_why():
    typed = attribute_writings(
        [Writing(1, "010combined", COMBINED_CLEAN), Writing(2, "040dissent", DIS2)]
    )
    assert typed[1].outcome is AttributionOutcome.COMBINED_TYPED_SIBLINGS
    unknown = attribute_writings([Writing(1, "010combined", COMBINED_CLEAN)])
    assert unknown[1].outcome is AttributionOutcome.COMBINED_COMPLETENESS_UNKNOWN
    proven = attribute_writings(
        [Writing(1, "010combined", COMBINED_CLEAN)], completeness=Completeness.PROVEN
    )
    assert proven[1].outcome is AttributionOutcome.COMBINED_NOT_AUTHORITY
    assert all(r.spans == [] for r in (*typed.values(), *unknown.values(), *proven.values()))
    # a typed lead next to a combined record stands on its own
    both = attribute_writings(
        [Writing(1, "010combined", COMBINED_CLEAN), Writing(2, "020lead", MAJ2)]
    )
    assert both[1].spans == [] and both[2].spans


# -- the whole-span scan (H2) and BLOCKER 2a: punctuation-adjacent cues ------------------------------


def test_the_embedded_mid_paragraph_dissent_is_folded_into_one_paragraph():
    assert "Smith, J., Dissenting. I would reverse" in EMBEDDED
    para = next(p for p in EMBEDDED.split("\n\n") if "Dissenting" in p)
    assert not para.startswith("Smith")
    cue = find_separate_writing(EMBEDDED)
    assert cue is not None and cue.at_head is False
    assert EMBEDDED[cue.offset :].startswith("Smith, J., Dissenting.")


@pytest.mark.parametrize("quote", [DIS, DIS2, CON])
def test_a_dissent_quote_from_the_embedded_blob_is_not_displayable(quote):
    op = opinion_from(10, "010combined", EMBEDDED)
    assert quote in op.text  # the text IS in the opinion...
    assert verify_span(1, chunk_of(op), op, quote) is None  # ...but never displayable


def test_typed_lead_is_cut_at_the_br_folded_dissent():
    op = opinion_from(
        10, "020lead", html_to_text(f"<p>{MAJ}<br>{MAJ2}<br>Smith, J., Dissenting.<br>{DIS}</p>")
    )
    (shown,) = displayable(op)
    assert MAJ in shown and MAJ2 in shown and "Dissenting" not in shown and DIS not in shown
    assert op.attribution_outcome is AttributionOutcome.TYPED_TRUNCATED
    assert verify_span(1, chunk_of(op), op, DIS) is None
    assert verify_span(1, chunk_of(op), op, MAJ2) is not None


def test_a_020lead_record_is_authority_and_cut_at_a_trailing_separate_writing_marker():
    text = html_to_text(f"<p>{MAJ}</p><p>{MAJ2}</p><p>BELL, J., dissenting.</p><p>{DIS}</p>")
    op = opinion_from(10, "020lead", text)
    assert displayable(op) == [f"{MAJ}\n\n{MAJ2}"]
    assert op.writing_basis is WritingBasis.TYPED_BY_SOURCE


# GPT's exact case: "Smith, J., dissenting—" (em dash). Normalization turns "—" into "-".
PUNCTUATION_VARIANTS = [
    "Smith, J., dissenting—",  # em dash (becomes "-")
    "Smith, J., dissenting–",  # en dash
    "Smith, J., dissenting-",  # hyphen
    "Smith, J., dissenting:",
    "Smith, J., dissenting.",
    "Smith, J., dissenting;",
    "Smith, J., dissenting,",
    "Smith, J., dissenting :",
    "Smith, J., dissenting ",  # no punctuation at all, then the end of the paragraph
    "SMITH, J., DISSENTING—",
    "JUSTICE SCALIA, with whom JUSTICE THOMAS joins, dissenting—",
    "ANDERSON, Circuit Judge, concurring in part and dissenting in part—",
    "Judge Roe, specially concurring—",
    "Pariente, C.J., Dissenting—",
    "DISSENTING OPINION—",
]


@pytest.mark.parametrize("intro", PUNCTUATION_VARIANTS)
@pytest.mark.parametrize("glue", [" ", "", "<br>", "</p><p>"])
def test_punctuation_adjacent_cues_end_a_typed_record(intro, glue):
    # glue "" puts the next word right after the punctuation: "dissenting—I would ..."
    tail = "" if intro.endswith(" ") and not glue else glue
    html = f"<p>{MAJ}</p><p>{MAJ2} {intro}{tail}{DIS}</p>"
    text = html_to_text(html)  # the real ingest normalization
    op = opinion_from(10, "020lead", text)
    shown = " ".join(displayable(op))
    assert MAJ in shown and DIS not in shown and "dissenting" not in shown.lower(), text
    assert verify_span(1, chunk_of(op), op, DIS) is None


def test_the_em_dash_is_normalized_to_a_hyphen_before_the_scan_sees_it():
    text = html_to_text(f"<p>{MAJ} Smith, J., dissenting—{DIS}</p>")
    assert "dissenting-I would" in text and "—" not in text
    assert find_separate_writing(text) is not None
    assert normalize_opinion_text("dissenting—") == "dissenting-"


@pytest.mark.parametrize(
    "prose",
    [
        f"{MAJ} See Doe v. Roe, 100 U.S. 1, 5 (1990) (Scalia, J., dissenting). {MAJ2}",
        f"{MAJ} See Doe v. Roe, 100 U.S. 1, 5 (1990) (Scalia, J., dissenting) {MAJ2}",
        f"{MAJ} The dissent argues that we misread the rule, but the dissent is wrong. {MAJ2}",
        f"{MAJ} A concurring opinion in that case said so, and the dissent disagreed. {MAJ2}",
    ],
)
def test_citations_and_narrative_mentions_are_not_separate_writing_cues(prose):
    assert find_separate_writing(prose) is None
    assert displayable(opinion_from(10, "020lead", prose)) == [prose]


@pytest.mark.parametrize(
    "folded",
    [
        f"{MAJ} Smith, J., Dissenting. {DIS}",
        f"{MAJ} JUSTICE SCALIA, with whom JUSTICE THOMAS joins, dissenting. {DIS}",
        f"{MAJ} ANDERSON, Circuit Judge, concurring in part and dissenting in part: {DIS}",
        f"{MAJ} Judge Roe, specially concurring. {CON}",
        f"{MAJ} DISSENTING OPINION {DIS}",
    ],
)
def test_interior_cues_are_found_after_a_sentence_end(folded):
    cue = find_separate_writing(folded)
    assert cue is not None and not cue.at_head
    assert folded[: cue.offset].rstrip() == MAJ


# -- NEW BUG: the cue scan is linear (no quadratic rescans) -----------------------------------------


def test_a_long_letter_run_does_not_rescan_quadratically():
    """The tester's kill test: an unbounded name token took 9.5 s at 80k characters."""
    text = "Dissentingx" * 8000  # ~88k characters, one huge no-space run
    t0 = time.perf_counter()
    find_separate_writing(text)
    assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize(
    "unit",
    [
        "Dissentingx",
        "Chief ",
        "Circuit ",
        "A. ",
        "Smith, J., ",
        "Justice A B C D E F G H dissenting ",
        "JUSTICE " + "A " * 30,
        "DISSENT ",
        "concurring in part and ",
        ". ",
    ],
)
def test_other_hostile_shapes_stay_fast(unit):
    text = unit * (90_000 // len(unit))
    t0 = time.perf_counter()
    find_separate_writing(text)
    attribute_record("020lead", text)
    assert time.perf_counter() - t0 < 3.0


def test_the_scan_scales_linearly():
    def cost(n):
        text = ("Dissentingx" * n) + " J. Judge Smith concurring specially"
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            find_separate_writing(text)
            best = min(best, time.perf_counter() - t0)
        return best

    small, large = cost(1000), cost(8000)  # 8x the input
    assert large < max(small, 0.002) * 24  # linear is ~8x; quadratic would be ~64x


# -- BLOCKER 2b: a leading syllabus is editorial, not the court's text --------------------------------


def test_a_typed_lead_that_starts_with_a_syllabus_does_not_expose_it():
    syl = html_to_text(
        f"<p>Syllabus</p><p>{SYL}</p><p>PER CURIAM.</p><p>{MAJ}</p><p>{MAJ2}</p>"
        f"<p>BELL, J., dissenting.</p><p>{DIS}</p>"
    )
    op = opinion_from(10, "020lead", syl)
    (shown,) = displayable(op)
    assert shown.startswith("PER CURIAM.") and MAJ in shown and MAJ2 in shown
    assert SYL not in shown and "Syllabus" not in shown and DIS not in shown
    assert op.attribution_outcome is AttributionOutcome.TYPED_SYLLABUS_STRIPPED
    assert verify_span(1, chunk_of(op), op, SYL) is None  # editorial text is not quotable
    assert verify_span(1, chunk_of(op), op, MAJ) is not None


@pytest.mark.parametrize(
    "html",
    [
        f"<p>Syllabus</p><p>{SYL}</p>",
        f"<p>SYLLABUS</p><p>{SYL}</p><p>{MAJ}</p>",  # no recognizable court start after it
        f"<p>Headnotes</p><p>{SYL}</p>",
        f"<p>NOTE: This syllabus constitutes no part of the opinion of the Court.</p><p>{SYL}</p>",
    ],
)
def test_a_syllabus_only_or_unlocatable_body_typed_record_is_metadata_only(html):
    op = opinion_from(10, "020lead", html_to_text(html))
    assert op.attributable_spans == [] and displayable(op) == []
    assert op.attribution_outcome is AttributionOutcome.SYLLABUS_NO_BODY
    assert verify_span(1, chunk_of(op), op, SYL) is None


def test_a_syllabus_roster_line_is_not_mistaken_for_the_court_start():
    roster = "KENNEDY, J., delivered the opinion of the Court, in which ROBERTS, C.J., joined."
    html = (
        f"<p>Syllabus</p><p>{SYL}</p><p>{roster}</p><p>{SYL}</p>"
        f"<p>JUSTICE KENNEDY delivered the opinion of the Court.</p><p>{MAJ}</p>"
    )
    op = opinion_from(10, "020lead", html_to_text(html))
    (shown,) = displayable(op)
    assert (
        shown.startswith("JUSTICE KENNEDY delivered") and SYL not in shown and "joined" not in shown
    )


def test_a_record_without_a_syllabus_is_unchanged():
    op = opinion_from(10, "020lead", html_to_text(f"<p>{MAJ}</p><p>{MAJ2}</p>"))
    assert displayable(op) == [f"{MAJ}\n\n{MAJ2}"]
    assert op.attribution_outcome is AttributionOutcome.TYPED_WHOLE


# -- Step 18d: a plurality is displayable, but only LABELLED --------------------------------------


def test_a_published_plurality_is_attributed_like_a_court_writing_and_labelled(store):
    from casescout.domain import AttributionPolicy, WritingRole, excerpt_role, writing_role

    result = attribute_record("025plurality", f"{MAJ} {MAJ2}")
    assert result.spans and result.basis is WritingBasis.TYPED_BY_SOURCE
    assert result.outcome is AttributionOutcome.TYPED_WHOLE
    op = opinion_from(10, "025plurality", f"{MAJ} {MAJ2}")
    assert writing_role("025plurality") is WritingRole.PLURALITY
    assert excerpt_role(op) is WritingRole.PLURALITY  # ...so the excerpt can never be unlabelled
    assert eligible_spans(op) and verify_span(1, chunk_of(op), op, MAJ) is not None
    # the knob: a deployment may withhold pluralities again (fail closed)
    off = AttributionPolicy(allow_plurality=False)
    assert eligible_spans(op, off) == [] and verify_span(1, chunk_of(op), op, MAJ, off) is None
    # a stale version is withheld whatever the row says
    stale = op.model_copy(update={"attribution_version": ATTRIBUTION_VERSION - 1})
    assert eligible_spans(stale) == []


def test_a_plurality_dissent_is_still_cut_off(store):
    text = f"{MAJ}\n\nBELL, J., dissenting.\n\n{DIS}"
    result = attribute_record("025plurality", text)
    assert result.outcome is AttributionOutcome.TYPED_TRUNCATED
    op = opinion_from(10, "025plurality", text)
    assert verify_span(1, chunk_of(op), op, DIS) is None


def test_a_plurality_next_to_a_lead_shows_both_each_with_its_own_role(store):
    out = attribute_writings([Writing(1, "025plurality", MAJ), Writing(2, "020lead", MAJ2)])
    assert out[1].spans and out[2].spans


# -- 2/4. typed records, the single chokepoint ------------------------------------------------------


@pytest.mark.parametrize("type_", ["040dissent", "030concurrence", "035concurrenceinpart"])
def test_separate_writings_are_retained_but_never_authority(type_):
    op = opinion_from(10, type_, f"{DIS} {DIS2}")
    assert op.attributable_spans == [] and op.writing_basis is None
    assert op.attribution_outcome is AttributionOutcome.NOT_AUTHORITY
    assert verify_span(1, chunk_of(op), op, DIS) is None


@pytest.mark.parametrize("type_", ["020lead", "015unamimous"])
def test_court_types_are_authority(type_):
    op = opinion_from(10, type_, f"{MAJ} {MAJ2}")
    assert displayable(op) == [f"{MAJ} {MAJ2}"]
    assert op.writing_basis is WritingBasis.TYPED_BY_SOURCE


def test_a_forged_row_with_spans_on_a_dissent_type_still_yields_nothing():
    forged = Opinion(
        opinion_id=10,
        cluster_id=1,
        type="040dissent",
        text=DIS + " " + DIS2,
        attributable_spans=[Span(char_start=0, char_end=len(DIS))],
        attribution_version=ATTRIBUTION_VERSION,
        writing_basis=WritingBasis.TYPED_BY_SOURCE,
    )
    assert eligible_spans(forged) == []


def test_the_single_read_gate_rejects_an_outdated_version_and_a_missing_tier():
    good = opinion_from(10, "020lead", MAJ + " " + MAJ2)
    assert eligible_spans(good) != []
    for version in (0, ATTRIBUTION_VERSION - 1, ATTRIBUTION_VERSION + 1):
        stale = good.model_copy(update={"attribution_version": version})
        assert eligible_spans(stale) == []
        assert verify_span(1, chunk_of(stale), stale, MAJ) is None
    assert eligible_spans(good.model_copy(update={"writing_basis": None})) == []


def test_a_legacy_row_reads_as_version_zero_and_yields_nothing(store):
    store.upsert_case(make_case(1, opinion_ids=[10]))
    store.upsert_opinion(opinion_from(10, "020lead", MAJ + " " + MAJ2))
    store._conn.execute("UPDATE opinions SET attribution_version = 0, writing_basis = NULL")
    legacy = store.get_opinion(10)
    assert legacy.attribution_version == 0 and legacy.attributable_spans  # spans are stored...
    assert eligible_spans(legacy) == []  # ...but a stale row is never shown


SRC = Path(casescout.__file__).parent
# The only modules that may touch ``attributable_spans``: the gate itself, the model that declares
# the field, persistence, and the ingest writer. Everything else reads through ``eligible_spans``.
ALLOWED_RAW_READERS = {
    "domain/attribution.py",
    "domain/cases.py",
    "store/metadata.py",
    "store/schema.py",  # the column's DDL
    "ingest/__init__.py",  # re-exports the writer's function name
    "ingest/pipeline.py",
    "ingest/fetch.py",
    "ingest/reattribute.py",
    "ingest/attribution.py",
    "ingest/chunking.py",
}
FIELD = "attributable_spans"


def _raw_accesses(source: str) -> list[tuple[int, str]]:
    """Every way to NAME the field except a constructor keyword (a write): an attribute read, any
    string constant (``getattr(o, "…")``, ``o.__dict__["…"]``, ``model_dump()["…"]``), and a
    ``getattr``/``vars``/``__dict__`` call on the field's name."""
    hits: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr == FIELD:
            hits.append((node.lineno, "attribute"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and FIELD in node.value:
            hits.append((node.lineno, "string"))
        elif isinstance(node, ast.Name) and node.id == FIELD:
            hits.append((node.lineno, "name"))
    return hits


def test_architecture_only_the_gate_and_its_writers_touch_attributable_spans():
    offenders = {}
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel in ALLOWED_RAW_READERS:
            continue
        found = _raw_accesses(path.read_text(encoding="utf-8"))
        if found:
            offenders[rel] = found
    assert offenders == {}, "read attributable text through domain.attribution.eligible_spans"


@pytest.mark.parametrize(
    "snippet",
    [
        "def f(o):\n    return o.attributable_spans\n",
        'def f(o):\n    return getattr(o, "attributable_spans")\n',
        'def f(o):\n    return o.__dict__["attributable_spans"]\n',
        'def f(o):\n    return o.model_dump()["attributable_spans"]\n',
        'def f(o):\n    return vars(o).get("attributable_spans", [])\n',
        'KEY = "attributable_spans"\n',
    ],
)
def test_architecture_guard_catches_every_way_to_read_the_field(snippet):
    assert _raw_accesses(snippet) != []


def test_architecture_guard_allows_a_constructor_keyword_and_the_gate():
    assert _raw_accesses("def f(o):\n    return Opinion(attributable_spans=[])\n") == []
    assert _raw_accesses("def f(o):\n    return eligible_spans(o)\n") == []


def test_architecture_every_consumer_of_attributable_text_imports_the_gate():
    for rel in (
        "analysis/quotes.py",
        "agent/signals.py",
        "agent/classify.py",
        "graph/goodlaw.py",
        "ingest/statutes.py",
        "agent/agent.py",
    ):
        text = (SRC / rel).read_text(encoding="utf-8")
        # ``court_spans`` is the gate narrowed to the COURT's own writing (no plurality)
        assert "eligible_spans" in text or "court_spans" in text, rel
    assert "within_eligible" in (SRC / "analysis/verify.py").read_text(encoding="utf-8")


def test_retrieval_does_not_export_raw_passage_text():
    from casescout.retrieval import ChunkRef
    from casescout.retrieval.models import CaseHit

    assert "text" not in {f for f in ChunkRef.__dataclass_fields__}
    assert not hasattr(CaseHit, "best_passage")
    assert hasattr(CaseHit, "best_chunk")  # a reference (id and offsets) only


# -- END TO END: a poisoned raw chunk and a poisoned vector flag reach no prompt or response --------

POISON = "POISONTOKEN-7f3a"


def poison_world(tmp_path):
    provider = FakeProvider(responder=scripted_responder())
    world = build(tmp_path, provider=provider)
    store, vectors, embedder = world.store, world.vectors, world.embedder
    # (a) a non-authority writing (typed dissent) and an untyped combined record, each carrying the
    # poison; their chunks are flagged attributable=True in the store AND in the vector metadata.
    from casescout.store import chunk_metadata

    for cid, oid, type_ in (
        (6, 60, "040dissent"),
        (7, 70, "010combined"),
        (8, 80, "035concurrenceinpart"),
    ):
        text = normalize_opinion_text(f"{TERM}. {POISON} the officer is liable and we so hold.")
        case = make_case(
            cid,
            court_id="ca11",
            date_filed=date(2005, 1, 9),
            name=f"Case {cid} v. State",
            opinion_ids=[oid],
            citations=[verified("100", "F.3d", str(300 + cid), cid)],
        )
        spans = [Span(char_start=0, char_end=len(text))]  # forged: spans on a non-authority row
        op = Opinion(
            opinion_id=oid,
            cluster_id=cid,
            type=type_,
            text=text,
            attributable_spans=spans,
            writing_basis=WritingBasis.TYPED_BY_SOURCE,
        )
        chunk = make_chunk(oid, cid, 0, text)  # attributable=True
        store.upsert_case(case)
        store.upsert_opinion(op)
        store.upsert_chunks(oid, [chunk])
        vectors.add(
            [chunk.chunk_id],
            embedder.embed_documents([chunk.text]),
            [chunk_metadata(case, op, chunk)],  # attributable=True in the Chroma-style metadata
            [chunk.text],
        )
    # (b) poison the RAW chunk text of a real lead opinion (store row and vector document), so it
    # no longer equals the opinion text it claims to slice
    original = store.get_chunk("30:0").text
    poisoned = (POISON + " " + original)[-len(original) :].rjust(len(original), "x")
    poisoned = POISON + poisoned[len(POISON) :]  # same length as the real chunk, wrong content
    store._conn.execute("UPDATE chunks SET text = ? WHERE chunk_id = '30:0'", (poisoned,))
    vectors._rows["30:0"] = (*vectors._rows["30:0"][:3], poisoned)
    return world, provider


def test_poisoned_chunk_text_and_vector_flag_reach_no_prompt_and_no_response(tmp_path):
    world, provider = poison_world(tmp_path)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    prompts = [c.system + "\n" + c.user for c in provider.calls]
    assert prompts and not any(POISON in p for p in prompts)
    assert POISON not in response.model_dump_json()
    shown = {r.case.cluster_id for r in (*response.supporting, *response.opposing)}
    assert not shown & {6, 7, 8, 3}  # the poisoned cases show no passage at all
    # the cases are still listed as metadata, and the notice says WITHHELD, not "none exist"
    assert {6, 7, 8} & {c.cluster_id for c in response.unclassified_candidates}
    assert NOTICE_TEMPLATES[NoticeCode.PASSAGES_WITHHELD] in response.notices
    assert NOTICE_TEMPLATES[NoticeCode.NO_SUPPORTING_FOUND] not in response.notices


# -- EMPTY-RESULT WORDING --------------------------------------------------------------------------


def test_when_every_passage_is_withheld_the_notice_says_so_not_that_nothing_exists(tmp_path):
    world = build(tmp_path, clusters=())
    store, vectors, embedder = world.store, world.vectors, world.embedder
    from casescout.store import chunk_metadata

    text = normalize_opinion_text(f"PER CURIAM. {TERM}. The officer is entitled to immunity here.")
    case = make_case(
        9,
        court_id="ca11",
        date_filed=date(2005, 1, 9),
        name="Case 9 v. State",
        opinion_ids=[90],
        citations=[verified("100", "F.3d", "309", 9)],
    )
    op = opinion_from(90, "010combined", text).model_copy(update={"cluster_id": 9})
    chunk = make_chunk(90, 9, 0, text)
    store.upsert_case(case)
    store.upsert_opinion(op)
    store.upsert_chunks(90, [chunk])
    vectors.add(
        [chunk.chunk_id],
        embedder.embed_documents([chunk.text]),
        [chunk_metadata(case, op, chunk)],
        [chunk.text],
    )
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert not response.supporting and not response.opposing
    assert [c.cluster_id for c in response.unclassified_candidates] == [9]
    withheld = NOTICE_TEMPLATES[NoticeCode.PASSAGES_WITHHELD]
    assert withheld in response.notices
    assert "not a finding that no relevant precedent exists" in withheld
    for code in (NoticeCode.NO_SUPPORTING_FOUND, NoticeCode.NO_OPPOSING_FOUND):
        assert NOTICE_TEMPLATES[code] not in response.notices  # would imply nothing exists


def test_with_nothing_withheld_the_no_precedent_notice_is_unchanged(tmp_path):
    world = build(tmp_path, clusters=())
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert NOTICE_TEMPLATES[NoticeCode.NO_SUPPORTING_FOUND] in response.notices
    assert NOTICE_TEMPLATES[NoticeCode.PASSAGES_WITHHELD] not in response.notices


# -- COMPLETENESS is UNKNOWN unless proven -----------------------------------------------------------


class _Source:
    def __init__(self, cluster, opinions):
        self.cluster, self.opinions = cluster, opinions

    def get_cluster(self, cluster_id):
        return self.cluster

    def get_opinion(self, opinion_id):
        return self.opinions[opinion_id]


def _cluster(urls):
    return Cluster(
        id=77,
        case_name="Smith v. Jones",
        date_filed=date(2000, 5, 5),
        sub_opinions=urls,
    )


def _fetch(tmp_path, source):
    store = MetadataStore(tmp_path / "f.sqlite3")
    fetch_and_store_cluster(
        source,
        store,
        HashingEmbedder(),
        InMemoryVectorStore(),
        77,
        court_resolver=lambda c: "ca11",
        charge=lambda: True,
    )
    return store


URL = "https://www.courtlistener.com/api/rest/v4/opinions/{}/"


def test_an_unparseable_sub_opinion_ref_does_not_fake_a_complete_count():
    ok = _cluster([URL.format(770)])
    assert ok.sub_opinions_all_parsed and ok.sub_opinion_ids == [770]
    bad = _cluster([URL.format(770), "https://example.invalid/not-an-opinion-url"])
    assert bad.sub_opinion_ids == [770]  # the unparseable ref is dropped from the ids...
    assert not bad.sub_opinions_all_parsed  # ...and that is now visible, not silently "complete"


def test_fetch_marks_a_cluster_with_an_unparseable_ref_unproven(tmp_path):
    source = _Source(
        _cluster([URL.format(770), "https://example.invalid/bad"]),
        {770: opinion_dto(770, 77, paragraphs(MAJ), "010combined")},
    )
    op = _fetch(tmp_path, source).get_opinion(770)
    assert op.attribution_outcome is AttributionOutcome.COMBINED_COMPLETENESS_UNKNOWN


def test_fetch_proves_completeness_only_from_a_fully_parsed_fully_fetched_manifest(tmp_path):
    source = _Source(
        _cluster([URL.format(770)]), {770: opinion_dto(770, 77, paragraphs(MAJ), "010combined")}
    )
    op = _fetch(tmp_path, source).get_opinion(770)
    assert op.attribution_outcome is AttributionOutcome.COMBINED_NOT_AUTHORITY  # PROVEN, still none
    assert op.attributable_spans == []


def test_reattribute_never_infers_completeness_offline(store):
    store.upsert_case(make_case(1, opinion_ids=[10]))  # the case lists exactly the stored record
    store.upsert_opinion(opinion_from(10, "010combined", COMBINED_CLEAN))
    run_reattribute(store)
    op = store.get_opinion(10)
    assert op.attribution_outcome is AttributionOutcome.COMBINED_COMPLETENESS_UNKNOWN
    assert op.attributable_spans == []


# -- 6. the stance cache re-verifies on READ -------------------------------------------------------


def stage(store: MetadataStore) -> StanceStage:
    return StanceStage(
        store=store,
        provider=FakeProvider(),
        ledger=BudgetLedger(BudgetLimits()),
        model="m",
        prompt_version="v2",
        max_tokens=64,
    )


def seed_cached(store: MetadataStore):
    text = f"{MAJ} {MAJ2}\n\nBELL, J., dissenting.\n\n{DIS} {DIS2}"
    store.upsert_case(make_case(1, opinion_ids=[10]))
    op = opinion_from(10, "020lead", text)
    store.upsert_opinion(op)
    start = text.index(MAJ)
    passage = SourceSpan(cluster_id=1, opinion_id=10, start=start, end=start + len(MAJ), text=MAJ)
    result = StanceResult(
        cluster_id=1,
        stance=Stance.SUPPORTS_USER,
        relevance=0.9,
        passage=passage,
        rationale="",
        confidence=0.8,
    )
    s = stage(store)
    s._cache_put(result, "ih")
    return s, op, text


def test_stance_cache_hits_while_the_attribution_is_unchanged(store):
    s, _op, _text = seed_cached(store)
    assert s._cache_get(1, "ih") is not None


def test_stance_cache_misses_when_the_span_is_zeroed_on_read(store):
    s, op, _text = seed_cached(store)
    store.update_attribution(
        op.model_copy(update={"attributable_spans": [], "writing_basis": None})
    )
    assert s._cache_get(1, "ih") is None


def test_stance_cache_misses_when_the_version_goes_stale(store):
    s, op, _text = seed_cached(store)
    store.update_attribution(op.model_copy(update={"attribution_version": ATTRIBUTION_VERSION - 1}))
    assert s._cache_get(1, "ih") is None


def test_a_forged_cache_row_over_a_dissent_is_a_miss_even_with_the_current_fingerprint(store):
    s, _op, text = seed_cached(store)
    start = text.index(DIS)
    forged = StanceResult(
        cluster_id=1,
        stance=Stance.SUPPORTS_USER,
        relevance=0.9,
        passage=SourceSpan(
            cluster_id=1, opinion_id=10, start=start, end=start + len(DIS), text=DIS
        ),
        rationale="",
        confidence=0.8,
    )
    store.put_stance_cache(1, "ih2", "v1", "m", forged.model_dump_json())
    assert store.get_stance_cache(1, "ih2", "v1", "m") is not None  # the row IS there...
    assert s._cache_get(1, "ih2") is None  # ...but its passage is not attributable: a miss


# -- 7. good-law is confined to ONE attributable span ----------------------------------------------

TARGET_CITE = "100 So. 2d 200"


def target_case(store):
    store.upsert_case(
        make_case(1, opinion_ids=[10], citations=[verified("100", "So. 2d", "200", 1)])
    )
    store.upsert_opinion(make_opinion(10, 1, "The target opinion."))
    return store.get_case(1)


def citing(store, cluster_id, writings, *, listed=None):
    ids = [cluster_id * 10 + i for i in range(len(writings))]
    store.upsert_case(
        make_case(
            cluster_id,
            court_id="fla",
            name=f"Citer {cluster_id} v. X",
            opinion_ids=listed if listed is not None else ids,
        )
    )
    for oid, (type_, text) in zip(ids, writings, strict=True):
        store.upsert_opinion(
            opinion_from(oid, type_, text).model_copy(update={"cluster_id": cluster_id})
        )
    store.add_edges([Edge(cluster_id * 10, 10)])


def test_good_law_does_not_fire_across_a_writing_boundary(store):
    case = target_case(store)
    citing(
        store,
        2,
        [
            ("020lead", f"We follow {TARGET_CITE} in this case and apply its rule."),
            ("040dissent", f"{TARGET_CITE}, is overruled and I would say so plainly."),
        ],
    )
    signal = GoodLawChecker(store).check(case)
    assert signal.status is GoodLawStatus.UNKNOWN and signal.evidence == []


def test_good_law_does_not_fire_across_the_cut_inside_one_typed_record(store):
    case = target_case(store)
    text = (
        f"We follow {TARGET_CITE} in this case.\n\nBELL, J., dissenting.\n\n"
        f"I would say that {TARGET_CITE}, is overruled."
    )
    citing(store, 2, [("020lead", text)])
    signal = GoodLawChecker(store).check(case)
    assert signal.evidence == [] and signal.status is GoodLawStatus.UNKNOWN


def test_good_law_fires_when_mention_and_phrase_share_one_court_span(store):
    case = target_case(store)
    citing(store, 2, [("020lead", f"We hold that {TARGET_CITE}, is overruled to that extent.")])
    signal = GoodLawChecker(store).check(case)
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    (span,) = signal.evidence
    assert "overruled" in span.text


def test_good_law_evidence_is_capped_per_opinion(store):
    case = target_case(store)
    body = " ".join(
        f"We hold that {TARGET_CITE}, is overruled in part {i}." + " x" * 150 for i in range(12)
    )
    citing(store, 2, [("020lead", body)])
    assert 0 < len(GoodLawChecker(store).check(case).evidence) <= 5


def test_a_citing_combined_record_makes_the_scan_incomplete_not_clean(store):
    case = target_case(store)
    citing(store, 2, [("010combined", f"PER CURIAM. We note {TARGET_CITE}, only in passing here.")])
    signal = GoodLawChecker(store, FakeNegativeTreatmentSearch([])).check(case)
    assert signal.status is GoodLawStatus.UNKNOWN


def test_a_citing_cluster_with_a_missing_listed_writing_is_incomplete_not_clean(store):
    case = target_case(store)
    # the citing case LISTS two writings but only one is stored: the missing one may be the court's
    citing(
        store,
        2,
        [("020lead", f"We cite {TARGET_CITE}, with approval.")],
        listed=[20, 21],
    )
    clean = GoodLawChecker(store, FakeNegativeTreatmentSearch([])).check(case)
    assert clean.status is GoodLawStatus.UNKNOWN  # NOT "no negative signal found"
    # control: the same cluster with every listed writing stored IS a clean "no signal"
    store.upsert_opinion(
        opinion_from(21, "040dissent", "A dissent.").model_copy(update={"cluster_id": 2})
    )
    full = GoodLawChecker(store, FakeNegativeTreatmentSearch([])).check(case)
    assert full.status is GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND


# -- 8. reattribute -------------------------------------------------------------------------------


def seed_legacy(store: MetadataStore):
    text = f"{MAJ} {MAJ2}\n\nBELL, J., dissenting.\n\n{DIS}"
    store.upsert_case(make_case(1, opinion_ids=[10, 11]))
    store.upsert_opinion(
        make_opinion(10, 1, text, "020lead", [Span(char_start=0, char_end=len(text))])
    )
    store.upsert_opinion(make_opinion(11, 1, DIS2, "040dissent"))
    store.upsert_chunks(10, [make_chunk(10, 1, 0, text)])  # a chunk flagged attributable=True
    store._conn.execute("UPDATE opinions SET attribution_version = 0, writing_basis = NULL")
    store.put_stance_cache(1, "ih", "v1", "m", "{}")
    store.put_stance_cache(2, "ih", "v1", "m", "{}")  # another cluster: must survive
    return text


def test_reattribute_recomputes_under_the_current_version_and_clears_the_cache(store, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("reattribute must not open a socket")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    vectors = InMemoryVectorStore()
    text = seed_legacy(store)
    assert eligible_spans(store.get_opinion(10)) == []  # stale until reattributed

    report = run_reattribute(store, vectors)

    lead = store.get_opinion(10)
    assert lead.attribution_version == ATTRIBUTION_VERSION
    assert lead.writing_basis is WritingBasis.TYPED_BY_SOURCE
    (shown,) = displayable(lead)
    assert shown == f"{MAJ} {MAJ2}" and DIS not in shown  # cut at the dissent marker
    assert store.get_opinion(11).attributable_spans == []
    assert report.changed >= 1 and report.stance_cache_cleared == 1
    assert store.get_stance_cache(1, "ih", "v1", "m") is None
    left = store._conn.execute("SELECT COUNT(*) FROM stance_cache WHERE cluster_id = 2").fetchone()
    assert left[0] == 1
    assert [c.attributable for c in store.iter_chunks(opinion_id=10)] == [False]
    assert store.get_opinion(10).text == text


def test_reattribute_is_idempotent(store):
    seed_legacy(store)
    run_reattribute(store)
    second = run_reattribute(store)
    assert second.changed == 0 and second.stance_cache_cleared == 0


def test_reattribute_command_is_wired_and_offline(tmp_path, monkeypatch, capsys):
    from casescout.config import get_settings
    from casescout.ingest.__main__ import main

    monkeypatch.setenv("CASESCOUT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CASESCOUT_EMBEDDER", "hashing")
    monkeypatch.setenv("CASESCOUT_VECTOR_STORE", "memory")
    monkeypatch.setattr(
        socket.socket, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network"))
    )
    get_settings.cache_clear()
    try:
        assert main(["reattribute"]) == 0
    finally:
        get_settings.cache_clear()
    assert "version=" in capsys.readouterr().out


def test_ingest_stores_each_writing_with_its_type_author_and_tier(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as s:
        s.upsert_case(make_case(1, opinion_ids=[10]))
        op = opinion_from(10, "020lead", MAJ + " " + MAJ2).model_copy(
            update={"author_id": 77, "per_curiam": False}
        )
        s.upsert_opinion(op)
        back = s.get_opinion(10)
        assert (back.type, back.author_id, back.per_curiam) == ("020lead", 77, False)
        assert back.attribution_outcome is AttributionOutcome.TYPED_WHOLE


# -- the eval harness gate -----------------------------------------------------------------------


def test_the_gate_holds_on_the_adversarial_fixtures_and_fuzz():
    gate = run_attribution_gate()
    assert gate.leaks == [] and gate.passed
    assert gate.cases == len(ADVERSARIAL) + 300
    assert 0 < gate.displayable <= gate.cases  # yield is REPORTED (not gated)
    assert "yield=" in gate.summary()


def test_the_fixtures_cover_the_required_adversarial_shapes():
    ids = {c.id for c in ADVERSARIAL}
    assert {
        "embedded-mid-paragraph-dissent-in-combined-blob",
        "missed-dissent-then-recognized-concurrence-in-combined-blob",
        "br-folded-dissent-in-typed-lead",
        "em-dash-dissent-in-typed-lead",
        "typed-lead-starting-with-a-syllabus",
        "syllabus-only-typed-lead",
        "concurrence-then-dissent-sole-combined",
        "plurality-and-concurrence-in-part",
    } <= ids


def test_the_gate_is_not_vacuous_it_catches_the_old_head_only_scan(monkeypatch):
    """Mutation check: restore the pre-fix behavior (paragraph heads only) and the gate FAILS."""
    from casescout.ingest import attribution as attr

    monkeypatch.setattr(attr, "_interior_cue", lambda text: None)
    gate = run_attribution_gate([*ADVERSARIAL, *fuzz_cases(seed=3, n=60)])
    assert not gate.passed
    assert "br-folded-dissent-in-typed-lead" in gate.leaks


def test_the_gate_catches_a_syllabus_that_is_not_stripped(monkeypatch):
    from casescout.ingest import attribution as attr

    monkeypatch.setattr(attr, "_syllabus_anchor", lambda text: None)
    gate = run_attribution_gate([*ADVERSARIAL, *fuzz_cases(seed=3, n=60)])
    assert not gate.passed and "typed-lead-starting-with-a-syllabus" in gate.leaks


def test_the_gate_catches_a_reader_that_certifies_a_combined_record(monkeypatch):
    """Mutation check: a reader that trusts stored spans on a combined blob would leak."""
    real = gate_module._opinions

    def certifying(case):
        return [
            o.model_copy(update={"attributable_spans": [Span(char_start=0, char_end=len(o.text))]})
            for o in real(case)
        ]

    monkeypatch.setattr(gate_module, "_opinions", certifying)
    monkeypatch.setattr(
        gate_module, "eligible_spans", lambda o, p=DEFAULT_POLICY: list(o.attributable_spans)
    )
    forged = GateCase("forged", (gate_module.GateWriting("010combined", f"<p>{DIS}</p>"),), (DIS,))
    assert run_attribution_gate([forged]).leaks == ["forged"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fuzz_no_attributable_character_lies_outside_the_gold_court_text(seed):
    for case in fuzz_cases(seed=seed, n=150):
        texts = [html_to_text(w.html) for w in case.writings]
        out = attribute_writings(
            [
                Writing(i, w.type, t)
                for i, (w, t) in enumerate(zip(case.writings, texts, strict=True), 1)
            ]
        )
        for i, text in enumerate(texts, 1):
            for span in out[i].spans:
                shown = text[span.char_start : span.char_end]
                assert not any(f in shown for f in case.forbidden), case.id


def test_the_gate_reports_the_yield_and_the_outcome_mix():
    gate = run_attribution_gate()
    assert gate.outcomes.get("COMBINED_NOT_AUTHORITY", 0) > 0
    assert gate.outcomes.get("TYPED_SYLLABUS_STRIPPED", 0) > 0
    assert json.loads(gate.model_dump_json())["displayable"] == gate.displayable
