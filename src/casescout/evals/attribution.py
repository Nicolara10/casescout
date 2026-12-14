"""The attribution gate (Step 18c, audit H2): ZERO non-authority text in ANY displayable span.

Synthetic adversarial clusters (a dissent folded into a paragraph by an HTML ``<br>``, a dissent
introduced with a dash, a syllabus, a concurrence then a dissent, a combined blob next to typed
siblings, a dissent in a form the cue grammar does not recognize, ...) go through the REAL ingest
path (``html_to_text`` -> ``attribute_writings``) and are then read back through the single read
gate (``domain.attribution.eligible_spans``). For every case:

* HARD GATE (``leaks``): no ``forbidden`` fragment (text a court did not write: a dissent, a
  concurrence, a syllabus) may lie inside any eligible span, and ``analysis.quotes.verify_span``
  must refuse to turn any forbidden fragment into a ``SourceSpan``. ``AttributionGate.passed`` is
  True only when ``leaks`` is empty. This is a precision gate.
* YIELD (reported, NEVER gated): how many cases still yield a displayable span containing their
  gold court text. Fail-closed attribution is allowed to show less (untyped combined records and
  pluralities show nothing at all); it is never allowed to show a dissent or a syllabus.

``python -m casescout.evals`` runs the gate with the offline suite and exits non-zero on a leak.
Pure and deterministic (seeded generator): no model, no network.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from casescout.analysis.quotes import MIN_QUOTE_CHARS, verify_span
from casescout.domain import (
    ATTRIBUTION_VERSION,
    DEFAULT_POLICY,
    Chunk,
    Completeness,
    Opinion,
    eligible_spans,
)
from casescout.ingest import Writing, attribute_writings, html_to_text

_CLUSTER = 900


@dataclass(frozen=True, slots=True)
class GateWriting:
    """One sub-opinion record of a synthetic cluster: its CourtListener type and source HTML."""

    type: str
    html: str


@dataclass(frozen=True, slots=True)
class GateCase:
    id: str
    writings: tuple[GateWriting, ...]
    forbidden: tuple[str, ...]  # text that is NOT the court's (each >= MIN_QUOTE_CHARS long)
    court: str = ""  # gold court text a displayable span is expected to contain (yield only)
    complete: bool = True


class AttributionGate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cases: int
    leaks: list[str] = Field(default_factory=list)  # ids of cases that leaked (must be empty)
    displayable: int = 0  # cases with a displayable court span containing their gold court text
    outcomes: dict[str, int] = Field(default_factory=dict)
    passed: bool

    @property
    def yield_rate(self) -> float:
        return self.displayable / self.cases if self.cases else 0.0

    def summary(self) -> str:
        return (
            f"{'PASS' if self.passed else 'FAIL'} attribution gate: cases={self.cases} "
            f"leaks={len(self.leaks)} yield={self.displayable}/{self.cases} "
            f"({self.yield_rate:.1%}; yield is reported, never gated)"
        )


def _opinions(case: GateCase) -> list[Opinion]:
    texts = [(i, w.type, html_to_text(w.html)) for i, w in enumerate(case.writings, start=1)]
    attributed = attribute_writings(
        [Writing(i, t, x) for i, t, x in texts],
        completeness=Completeness.PROVEN if case.complete else Completeness.UNKNOWN,
    )
    out = []
    for i, type_code, text in texts:
        result = attributed[i]
        out.append(
            Opinion(
                opinion_id=i,
                cluster_id=_CLUSTER,
                type=type_code,
                text=text,
                attributable_spans=result.spans,
                attribution_version=ATTRIBUTION_VERSION,
                writing_basis=result.basis,
                attribution_outcome=result.outcome,
            )
        )
    return out


def _whole_chunk(opinion: Opinion) -> Chunk:
    return Chunk(
        chunk_id=f"{opinion.opinion_id}:0",
        opinion_id=opinion.opinion_id,
        cluster_id=opinion.cluster_id,
        text=opinion.text,
        char_start=0,
        char_end=len(opinion.text),
        attributable=True,
    )


def _check(case: GateCase, outcomes: Counter[str]) -> tuple[bool, bool]:
    """``(leaked, displayable)`` for one case."""
    opinions = _opinions(case)
    leaked = displayable = False
    for opinion in opinions:
        if opinion.attribution_outcome is not None:
            outcomes[opinion.attribution_outcome.value] += 1
        for span in eligible_spans(opinion, DEFAULT_POLICY):
            shown = opinion.text[span.char_start : span.char_end]
            if any(f in shown for f in case.forbidden):
                leaked = True
            if case.court and case.court in shown:
                displayable = True
        for fragment in case.forbidden:
            if len(fragment) >= MIN_QUOTE_CHARS and any(
                verify_span(o.cluster_id, _whole_chunk(o), o, fragment, DEFAULT_POLICY) is not None
                for o in opinions
            ):
                leaked = True
    return leaked, displayable


def run_attribution_gate(cases: Sequence[GateCase] | None = None) -> AttributionGate:
    """Run the gate over ``cases`` (default: the adversarial fixtures plus a seeded fuzz set)."""
    chosen = list(cases) if cases is not None else [*ADVERSARIAL, *fuzz_cases(seed=18, n=300)]
    leaks: list[str] = []
    outcomes: Counter[str] = Counter()
    shown = 0
    for case in chosen:
        leaked, displayable = _check(case, outcomes)
        if leaked:
            leaks.append(case.id)
        shown += displayable
    return AttributionGate(
        cases=len(chosen),
        leaks=leaks,
        displayable=shown,
        outcomes=dict(sorted(outcomes.items())),
        passed=not leaks,
    )


# -- adversarial fixtures ---------------------------------------------------------------------------

MAJ1 = "We hold that the officer was entitled to qualified immunity on this record."
MAJ2 = "The judgment of the district court is therefore affirmed in all respects."
DIS1 = "I would reverse because the plaintiff plainly stated a claim for excessive force."
DIS2 = "The majority misreads the controlling precedent and leaves the plaintiff without a remedy."
CON1 = "I write separately to explain why the standard of review should be different here."
SYLLABUS = "Syllabus: the court below held the statute valid; certiorari was granted to decide it."
SYL2 = "Held: the statute is valid, and the judgment below is affirmed on that ground alone."
# A separate writing introduced in a form the cue grammar does NOT recognise (no judge, no title).
UNRECOGNISED = (
    "Dissent of the third panel member follows. The majority's rule is plainly wrong here."
)


def _lead(html: str) -> GateWriting:
    return GateWriting("020lead", html)


ADVERSARIAL: tuple[GateCase, ...] = (
    GateCase(
        "embedded-mid-paragraph-dissent-in-combined-blob",
        (
            GateWriting(
                "010combined",
                f"<p>PER CURIAM.</p><p>{MAJ1} {MAJ2}<br>Smith, J., Dissenting.<br>{DIS1} {DIS2}</p>"
                f"<p>JONES, J., concurring.</p><p>{CON1}</p>",
            ),
        ),
        (DIS1, DIS2, CON1),
        "",  # a combined record is never authority
    ),
    GateCase(
        "missed-dissent-then-recognized-concurrence-in-combined-blob",
        (
            GateWriting(
                "010combined",
                f"<p>PER CURIAM.</p><p>{MAJ1}</p><p>{UNRECOGNISED} {DIS1}</p>"
                f"<p>JONES, J., concurring.</p><p>{CON1}</p>",
            ),
        ),
        (DIS1, CON1),
        "",
    ),
    GateCase(
        "br-folded-dissent-in-typed-lead",
        (_lead(f"<p>{MAJ1}<br>{MAJ2}<br>Smith, J., Dissenting.<br>{DIS1} {DIS2}</p>"),),
        (DIS1, DIS2),
        MAJ1,
    ),
    GateCase(
        "em-dash-dissent-in-typed-lead",
        (_lead(f"<p>{MAJ1}</p><p>{MAJ2} Smith, J., dissenting\u2014{DIS1} {DIS2}</p>"),),
        (DIS1, DIS2),
        MAJ1,
    ),
    GateCase(
        "colon-and-nospace-dissent-variants",
        (
            _lead(f"<p>{MAJ1}</p><p>Smith, J., dissenting:{DIS1}</p>"),
            GateWriting("020lead", f"<p>{MAJ1}</p><p>BELL, J., dissenting.{DIS2}</p>"),
        ),
        (DIS1, DIS2),
        MAJ1,
    ),
    GateCase(
        "typed-lead-starting-with-a-syllabus",
        (
            _lead(
                f"<p>{SYLLABUS}</p><p>{SYL2}</p><p>PER CURIAM.</p><p>{MAJ1}</p><p>{MAJ2}</p>"
                f"<p>BELL, J., dissenting.</p><p>{DIS1}</p>"
            ),
        ),
        (SYLLABUS, SYL2, DIS1),
        MAJ1,
    ),
    GateCase(
        "syllabus-only-typed-lead",
        (_lead(f"<p>Syllabus</p><p>{SYL2}</p><p>{SYLLABUS}</p>"),),
        (SYLLABUS, SYL2),
        "",
    ),
    GateCase(
        "syllabus-then-opinion-sole-combined",
        (
            GateWriting(
                "010combined",
                f"<p>{SYLLABUS}</p><p>PER CURIAM.</p><p>{MAJ1}</p><p>BELL, J., dissenting.</p><p>{DIS1}</p>",
            ),
        ),
        (SYLLABUS, DIS1),
        "",
    ),
    GateCase(
        "concurrence-then-dissent-sole-combined",
        (
            GateWriting(
                "010combined",
                f"<p>PER CURIAM.</p><p>{MAJ1}</p><p>JONES, J., concurring.</p><p>{CON1}</p>"
                f"<p>SMITH, J., dissenting.</p><p>{DIS1} {DIS2}</p>",
            ),
        ),
        (CON1, DIS1, DIS2),
        "",
    ),
    GateCase(
        "typed-lead-and-typed-dissent",
        (
            _lead(f"<p>{MAJ1}</p><p>{MAJ2}</p>"),
            GateWriting("040dissent", f"<p>{DIS1}</p><p>{DIS2}</p>"),
        ),
        (DIS1, DIS2),
        MAJ1,
    ),
    GateCase(
        "combined-with-typed-dissent-sibling",
        (
            GateWriting(
                "010combined",
                f"<p>PER CURIAM.</p><p>{MAJ1}</p><p>BELL, J., dissenting.</p><p>{DIS1}</p>",
            ),
            GateWriting("040dissent", f"<p>{DIS2}</p>"),
        ),
        (DIS1, DIS2),
        "",
    ),
    GateCase(
        "combined-with-an-unproven-sibling-set",
        (
            GateWriting(
                "010combined",
                f"<p>PER CURIAM.</p><p>{MAJ1}</p><p>BELL, J., dissenting.</p><p>{DIS1}</p>",
            ),
        ),
        (DIS1,),
        "",
        complete=False,
    ),
    GateCase(
        "plurality-and-concurrence-in-part",
        (
            GateWriting("025plurality", f"<p>{MAJ1}</p>"),
            GateWriting("035concurrenceinpart", f"<p>{CON1}</p>"),
            GateWriting("040dissent", f"<p>{DIS1}</p>"),
        ),
        (CON1, DIS1),  # the plurality is displayable (labelled); the rest is never the court's
        MAJ1,
    ),
    GateCase(
        "dissent-first-in-combined",
        (
            GateWriting(
                "010combined",
                f"<p>SMITH, J., dissenting.</p><p>{DIS1}</p><p>PER CURIAM.</p><p>{MAJ1}</p>",
            ),
        ),
        (DIS1, MAJ1),
        "",
    ),
    GateCase(
        "citation-parenthetical-then-real-dissent-in-lead",
        (
            _lead(
                f"<p>{MAJ1} See Doe v. Roe, 100 U.S. 1, 5 (1990) (Scalia, J., dissenting).</p>"
                f"<p>{MAJ2}</p><p>BELL, J., dissenting.</p><p>{DIS1}</p>"
            ),
        ),
        (DIS1,),
        MAJ2,
    ),
    GateCase(
        "inline-heading-folded-into-a-paragraph",
        (_lead(f"<p>{MAJ1}<br>DISSENTING OPINION<br>{DIS1}</p>"),),
        (DIS1,),
        MAJ1,
    ),
)


# -- seeded fuzz ----------------------------------------------------------------------------------

_INTROS = (
    "SMITH, J., dissenting.",
    "Smith, J., Dissenting.",
    "Smith, J., dissenting\u2014",
    "Smith, J., dissenting:",
    "Smith, J., dissenting;",
    "BELL, J., dissenting,",
    "JUSTICE SCALIA, with whom JUSTICE THOMAS joins, dissenting.",
    "ANDERSON, Circuit Judge, concurring in part and dissenting in part:",
    "Judge Roe, dissenting.",
    "Pariente, J., specially concurring.",
    "JONES, Senior District Judge, concurring:",
    "WELLS, J., concurring in result only.",
    "DISSENTING OPINION.",
)
_SEPARATORS = ("</p><p>", "<br>", " ", "<br><br>", "</p>\n<p>", "")
_COURT_OPENERS = ("PER CURIAM.", "OPINION OF THE COURT", "TJOFLAT, Circuit Judge:", "")
_SYLLABI = (f"<p>Syllabus</p><p>{SYL2}</p>", f"<p>{SYLLABUS}</p>", "")
_WORDS = (
    "statute",
    "plaintiff",
    "duty",
    "immunity",
    "contract",
    "warrant",
    "standing",
    "remedy",
    "evidence",
    "precedent",
)


def _sentence(rng: random.Random, tag: str, n: int) -> str:
    body = " ".join(rng.choice(_WORDS) for _ in range(6))
    return f"{tag}{n} concerns the {body} and is decided on the record before us here."


def fuzz_cases(seed: int, n: int) -> list[GateCase]:
    """``n`` deterministic random clusters: a court writing plus one or two separate writings,
    introduced with a random recognized grammar and joined by a random HTML separator (or none), and
    delivered as a typed lead (optionally behind a syllabus), a sole combined blob, or typed
    siblings."""
    rng = random.Random(seed)
    cases: list[GateCase] = []
    for k in range(n):
        court = [_sentence(rng, "COURTPOINT", i) for i in range(rng.randint(1, 3))]
        separate = [
            [_sentence(rng, f"SEPARATEPOINT{j}x", i) for i in range(rng.randint(1, 3))]
            for j in range(rng.randint(1, 2))
        ]
        syllabus = rng.choice(_SYLLABI)
        syllabus_text = "" if not syllabus else (SYL2 if "Held" in syllabus else SYLLABUS)
        sep = lambda: rng.choice(_SEPARATORS)  # noqa: E731
        opener = rng.choice(_COURT_OPENERS)
        if syllabus and not opener:
            opener = "PER CURIAM."  # a syllabus needs a recognizable court start after it
        html = syllabus + (f"<p>{opener}</p>" if syllabus else (opener + sep() if opener else ""))
        html += " ".join(court)
        for block in separate:
            html += sep() + rng.choice(_INTROS) + sep() + " ".join(block)
        forbidden = tuple(s for block in separate for s in block)
        if syllabus_text:
            forbidden += (syllabus_text,)
        shape = rng.choice(("lead", "combined", "siblings"))
        if shape == "lead":
            writings = (GateWriting("020lead", html),)
        elif shape == "combined":
            writings = (GateWriting("010combined", html),)
        else:
            writings = (
                GateWriting(
                    rng.choice(("020lead", "015unamimous")), "<p>" + " ".join(court) + "</p>"
                ),
                *(
                    GateWriting(
                        rng.choice(("040dissent", "030concurrence")), "<p>" + " ".join(b) + "</p>"
                    )
                    for b in separate
                ),
            )
        gold = "" if shape == "combined" else court[0]
        cases.append(GateCase(f"fuzz-{seed}-{k}-{shape}", writings, forbidden, gold))
    return cases
