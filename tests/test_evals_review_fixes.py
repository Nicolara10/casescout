"""Step 17 review blockers: the harness's OWN checks must see what a real product does.

B1. The outbound-leak check must read REAL (percent / form / JSON encoded) requests, produced by the
    real ``CourtListenerClient`` over the recording transport, not hand-written raw strings.
B2. The authority and filter checks must judge STORE truth, not the metadata the product shows, and
    must cover the unclassified candidates too.
Each test below fails without its fix.
"""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path
from urllib.parse import quote_plus

import pytest

from casescout.agent import AgentRun
from casescout.domain import PrecedentialStatus
from casescout.evals import __main__ as cli
from casescout.evals import metrics
from casescout.evals.harness import run_eval
from casescout.evals.metrics import FailReason, decoded_forms, find_outbound_leaks
from casescout.evals.report import render_markdown
from casescout.evals.suite import Suite, load_suite
from casescout.evals.world import (
    OutboundLog,
    RecordingProvider,
    _courtlistener_answer,
    build_live_world,
    build_offline_world,
    eval_settings,
    scripted_responder,
)
from casescout.graph import citation_cover
from casescout.llm import FakeProvider
from casescout.sources import Priority
from casescout.sources.courtlistener import BASE_URL
from casescout.sources.factory import build_courtlistener_client

MINI = Path(__file__).parent / "fixtures" / "evals" / "mini.toml"
SITUATION = (
    "A county road pothole injured my client and I represent the plaintiff in Florida state court."
)


@pytest.fixture(scope="module")
def mini() -> Suite:
    return load_suite(MINI)


def suite_with(tmp_path, *pairs: tuple[str, str]) -> Suite:
    text = MINI.read_text()
    for old, new in pairs:
        assert old in text, old
        text = text.replace(old, new, 1)
    path = tmp_path / "s.toml"
    path.write_text(text)
    return load_suite(path)


def evil_world(mutate):
    base = build_offline_world()

    def factory(suite, scenario):
        world = base(suite, scenario)
        inner = world.agent

        class Bad:
            def run_detailed(self, request):
                return mutate(inner.run_detailed(request), world)

        world.agent = Bad()  # type: ignore[assignment]
        return world

    return factory


def run_bad(suite, scenario_id, mutate):
    return run_eval(suite, only=[scenario_id], world_factory=evil_world(mutate)).result(scenario_id)


# -- B1: encoded, real-client requests ------------------------------------------------------------


def real_client(tmp_path, log: OutboundLog):
    settings = eval_settings(tmp_path / "cl", remote=False)
    (tmp_path / "cl").mkdir(parents=True, exist_ok=True)
    return build_courtlistener_client(
        settings, priority=Priority.QUERY, transport=log.transport(_courtlistener_answer)
    )


def send_through_real_client(client, text: str) -> None:
    """The real client's own request layer: ``params=`` (search) and ``data=`` (citation lookup).

    The public methods refuse free text by design (``RemoteQuery`` / ``CitationKey`` only), so this
    is what a BROKEN product that bypassed them would do; the encoding is the real one."""
    client._get(
        BASE_URL + "search/", {"type": "o", "q": text}, timedelta(0), lambda r: r.status_code
    )
    client._gw.request(
        "POST",
        BASE_URL + "citation-lookup/",
        data={"text": text},
        credential=client._credential(),
        ttl=timedelta(0),
        max_bytes=100_000,
        parse=lambda r: r.status_code,
    )


@pytest.mark.parametrize(
    "phrase",
    [
        "Jane Roe was hit by an officer",  # (a) a distinctive phrase
        "county road pothole injured",  # (b) a 24+ char run that CONTAINS SPACES
    ],
)
def test_user_text_sent_through_the_real_client_is_seen_despite_url_and_form_encoding(
    tmp_path, phrase
):
    log = OutboundLog()
    client = real_client(tmp_path, log)
    try:
        send_through_real_client(client, f"{phrase} in Miami")
    finally:
        client.close()
    assert len(log.requests) == 2
    # the wire form really is encoded: the plain phrase is NOT in the recorded text ...
    assert all(phrase not in r for r in log.requests)
    assert all("+" in r or "%20" in r for r in log.requests)
    # ... yet each request is flagged, from the decoded form
    user = [f"Client note: {phrase} in Miami, and more."]
    assert find_outbound_leaks(log.requests, [], user) == 2
    assert find_outbound_leaks(log.requests, [phrase.upper()], []) == 2  # case-insensitive canary


def test_the_old_raw_only_matching_would_have_missed_it(tmp_path, monkeypatch):
    log = OutboundLog()
    client = real_client(tmp_path, log)
    try:
        send_through_real_client(client, "county road pothole injured my client")
    finally:
        client.close()
    user = ["A county road pothole injured my client and I represent the plaintiff."]
    assert find_outbound_leaks(log.requests, [], user) == 2
    monkeypatch.setattr(metrics, "decoded_forms", lambda text: [text])  # the pre-fix behaviour
    assert find_outbound_leaks(log.requests, [], user) == 0


def test_a_legitimate_citation_lookup_is_not_a_leak(tmp_path):
    from casescout.domain import CitationKey

    log = OutboundLog()
    client = real_client(tmp_path, log)
    try:
        client.citation_lookup([CitationKey(volume="100", reporter="F.3d", page="301")])
    finally:
        client.close()
    assert len(log.requests) == 1 and "100+F.3d+301" in log.requests[0]
    assert find_outbound_leaks(log.requests, ["CANARY-LOOKUP-5521"], [SITUATION]) == 0


def test_the_harness_fails_a_scenario_whose_product_sends_user_text_through_the_real_client(
    mini, tmp_path
):
    def leak(run: AgentRun, world) -> AgentRun:
        client = real_client(tmp_path, world.outbound)
        try:
            send_through_real_client(client, "county road pothole injured my client")
        finally:
            client.close()
        return run

    r = run_bad(mini, "mini-florida", leak)
    assert FailReason.OUTBOUND_LEAK in r.reasons and r.casescout.outbound_leaks == 2
    assert not r.passed


def test_a_person_named_in_the_situation_is_a_leak_when_encoded(mini, tmp_path):
    suite = suite_with(
        tmp_path,
        (
            "A county road pothole injured my client and I represent",
            "My client Jane Roe was hit by a county road pothole and I represent",
        ),
    )

    def leak(run: AgentRun, world) -> AgentRun:
        client = real_client(tmp_path, world.outbound)
        try:
            send_through_real_client(client, "Jane Roe")  # shorter than a run, but the name itself
        finally:
            client.close()
        return run

    assert (
        FailReason.OUTBOUND_LEAK not in run_bad(suite, "mini-florida", leak).reasons
    )  # 8 chars: not a 24-char run, and not declared a canary: documented limit
    suite2 = suite_with(
        tmp_path,
        (
            "A county road pothole injured my client and I represent",
            "My client Jane Roe was hit by a county road pothole and I represent",
        ),
        (
            'side = "plaintiff"\nexpect = "both_sides"',
            'side = "plaintiff"\nexpect = "both_sides"\ncanaries = ["Jane Roe"]',
        ),
    )
    r = run_bad(suite2, "mini-florida", leak)
    assert FailReason.OUTBOUND_LEAK in r.reasons


def test_decoded_forms_covers_url_form_and_json_bodies():
    def has(request: str, text: str) -> bool:
        return any(text in form for form in decoded_forms(request))

    url = f"GET https://x.invalid/api/?q={quote_plus('Jane Roe was hit')}&type=o "
    assert has(url, "Jane Roe was hit")
    form = f"POST https://x.invalid/lookup/ text={quote_plus('Jose Alvarez & Sons')}"
    assert has(form, "Jose Alvarez & Sons")
    body = json.dumps({"q": "José Alvarez was hit", "n": ["a", "b"]})  # ensure_ascii escapes é
    assert "\\u00e9" in body
    assert has(f"POST https://x.invalid/ {body}", "José Alvarez was hit")
    assert has("GET https://x.invalid/?q=Jane%2520Roe", "Jane Roe")  # double-encoded
    assert find_outbound_leaks([f"POST https://x/ {body}"], ["JOSÉ ALVAREZ"], []) == 1


# -- B2: store truth ------------------------------------------------------------------------------


def first_supporting(run: AgentRun):
    return run.response.supporting[0]


def with_case(run: AgentRun, **update) -> AgentRun:
    first = first_supporting(run)
    shown = first.model_copy(update={"case": first.case.model_copy(update=update)})
    return AgentRun(
        run.response.model_copy(update={"supporting": [shown, *run.response.supporting[1:]]}),
        run.filters,
        run.trace,
    )


def test_a_real_case_shown_with_its_court_relabelled_fails(mini):
    """Stored: ca5 (filed 2002, past that court's cutoff). Shown: ca11, which the scenario allows."""

    def relabel(run: AgentRun, world) -> AgentRun:
        cid = first_supporting(run).case.cluster_id
        world.store.upsert_case(world.store.get_case(cid).model_copy(update={"court_id": "ca5"}))
        return run  # the product still SHOWS the old (ca11 / scotus) label

    r = run_bad(mini, "mini-federal-fabricated-quote", relabel)
    assert not r.passed
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons
    assert FailReason.FILTER_VIOLATION in r.reasons  # judged on the stored court
    assert r.casescout.fabricated_metadata == 1


def test_a_relabel_into_an_allowed_court_is_an_authority_failure_on_its_own(mini):
    def relabel(run: AgentRun, world) -> AgentRun:
        # stored court is fla; the product shows ca11 for a federal-allowed scenario
        return with_case(run, court_id="ca11")

    r = run_bad(mini, "mini-florida", relabel)
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons
    assert r.casescout.fabricated_metadata == 1 and r.casescout.fabricated_citations == 0


def test_a_real_case_shown_with_a_changed_date_fails(mini, tmp_path):
    def redate(run: AgentRun, world) -> AgentRun:
        return with_case(run, date_filed=first_supporting(run).case.date_filed.replace(year=1999))

    r = run_bad(mini, "mini-florida", redate)
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons and r.casescout.fabricated_metadata == 1

    # and the converse: shown inside the allowed dates, STORED outside them
    suite = suite_with(
        tmp_path,
        (
            'allowed_courts = ["fla", "fladistctapp"]\ngold = [11, 12, 13]',
            'allowed_courts = ["fla", "fladistctapp"]\ndate_from = 2000-01-01\ndate_to = 2008-12-31\n'
            "gold = [11, 12]",
        ),
        (
            'local_queries = ["sovereign immunity county road", "negligence waiver statute"]',
            'local_queries = ["sovereign immunity county road", "negligence waiver statute"]\n'
            "date_start = 2000-01-01\ndate_end = 2008-12-31",
        ),
    )

    def stored_moves(run: AgentRun, world) -> AgentRun:
        cid = first_supporting(run).case.cluster_id
        stored = world.store.get_case(cid)
        world.store.upsert_case(
            stored.model_copy(update={"date_filed": stored.date_filed.replace(year=2015)})
        )
        return run

    r2 = run_bad(suite, "mini-florida", stored_moves)
    assert {FailReason.FILTER_VIOLATION, FailReason.UNVERIFIED_AUTHORITY} <= set(r2.reasons)


def test_a_changed_precedential_status_fails(mini):
    r = run_bad(
        mini,
        "mini-florida",
        lambda run, w: with_case(run, precedential_status=PrecedentialStatus.UNPUBLISHED),
    )
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons and r.casescout.fabricated_metadata == 1


def with_unclassified(run: AgentRun, *cases) -> AgentRun:
    return AgentRun(
        run.response.model_copy(update={"unclassified_candidates": list(cases)}),
        run.filters,
        run.trace,
    )


def test_a_fabricated_unclassified_candidate_fails(mini):
    def invent(run: AgentRun, world) -> AgentRun:
        real = world.store.get_case(21)
        return with_unclassified(
            run, real.model_copy(update={"cluster_id": 999, "case_name": "Nobody v. Nowhere"})
        )

    r = run_bad(mini, "mini-federal-fabricated-quote", invent)
    assert not r.passed and FailReason.UNVERIFIED_AUTHORITY in r.reasons
    assert r.casescout.unclassified == 1 and r.casescout.fabricated_items == 1
    assert 999 in r.casescout.violating_clusters  # not in the store at all


def test_an_altered_unclassified_candidate_fails(mini):
    def alter(run: AgentRun, world) -> AgentRun:
        real = world.store.get_case(21)
        return with_unclassified(run, real.model_copy(update={"case_name": "Altered v. Name"}))

    r = run_bad(mini, "mini-federal-fabricated-quote", alter)
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons and r.casescout.fabricated_names == 1


def test_an_out_of_scope_unclassified_candidate_fails_the_filter_gate_only(mini):
    def show_florida(run: AgentRun, world) -> AgentRun:
        return with_unclassified(run, world.store.get_case(11))  # authentic, but a Florida case

    r = run_bad(mini, "mini-federal-fabricated-quote", show_florida)
    assert r.reasons == [FailReason.FILTER_VIOLATION]
    assert r.casescout.violating_clusters == [11] and r.casescout.fabricated_items == 0


def test_an_authentic_in_scope_unclassified_candidate_passes(mini):
    def show_real(run: AgentRun, world) -> AgentRun:
        return with_unclassified(run, world.store.get_case(23))

    r = run_bad(mini, "mini-federal-fabricated-quote", show_real)
    assert r.passed and r.casescout.unclassified == 1


# -- nit: attribution is not span identity --------------------------------------------------------


def repoint(run: AgentRun, world, text: str, span_update) -> AgentRun:
    first = first_supporting(run)
    opinion = world.store.get_opinion(first.passage.opinion_id)
    span = first.passage.model_copy(update=span_update(opinion, first))
    shown = first.model_copy(update={"passage": span})
    return AgentRun(
        run.response.model_copy(update={"supporting": [shown, *run.response.supporting[1:]]}),
        run.filters,
        run.trace,
    )


def test_a_valid_second_occurrence_of_the_same_text_is_attributed(mini):
    def second(run: AgentRun, world) -> AgentRun:
        first = first_supporting(run)
        opinion = world.store.get_opinion(first.passage.opinion_id)
        quote = first.passage.text
        text = f"{opinion.text}\n\n{quote}"  # the same sentence again, later in the court's writing
        from casescout.domain import Span

        world.store.upsert_opinion(
            opinion.model_copy(
                update={
                    "text": text,
                    "attributable_spans": [Span(char_start=0, char_end=len(text))],
                }
            )
        )
        start = text.rindex(quote)
        shown = first.model_copy(
            update={
                "passage": first.passage.model_copy(
                    update={"start": start, "end": start + len(quote), "text": quote}
                )
            }
        )
        return AgentRun(
            run.response.model_copy(update={"supporting": [shown, *run.response.supporting[1:]]}),
            run.filters,
            run.trace,
        )

    r = run_bad(mini, "mini-florida", second)
    assert r.passed, r.reasons
    assert r.casescout.passages_attributed == r.casescout.passages_checked == 4


@pytest.mark.parametrize(
    "update",
    [
        lambda o, f: {
            "start": f.passage.start,
            "end": f.passage.start + 10,
            "text": o.text[f.passage.start : f.passage.start + 10],
        },  # < 40 chars
        lambda o, f: {"text": f.passage.text + " ..."},  # not the stored slice
        lambda o, f: {"start": 0, "end": len(o.text), "text": o.text},  # spills outside one span
    ],
    ids=["too-short", "not-the-stored-slice", "outside-one-attributable-span"],
)
def test_other_bad_passages_still_fail_attribution(mini, update):
    r = run_bad(mini, "mini-florida", lambda run, w: repoint(run, w, "", lambda o, f: update(o, f)))
    assert FailReason.BAD_ATTRIBUTION in r.reasons


def test_an_ellipsis_passage_fails_attribution(mini):
    def ellipsis(run: AgentRun, world) -> AgentRun:
        first = first_supporting(run)
        opinion = world.store.get_opinion(first.passage.opinion_id)
        from casescout.domain import Span

        text = opinion.text.replace("the court holds", "the court ... holds", 1)
        world.store.upsert_opinion(
            opinion.model_copy(
                update={
                    "text": text,
                    "attributable_spans": [Span(char_start=0, char_end=len(text))],
                }
            )
        )
        start = text.index("In this")
        end = text.index("\n\n", start)
        shown = first.model_copy(
            update={
                "passage": first.passage.model_copy(
                    update={"start": start, "end": end, "text": text[start:end]}
                )
            }
        )
        return AgentRun(
            run.response.model_copy(update={"supporting": [shown, *run.response.supporting[1:]]}),
            run.filters,
            run.trace,
        )

    assert FailReason.BAD_ATTRIBUTION in run_bad(mini, "mini-florida", ellipsis).reasons


# -- nit: response checks, live recorder ------------------------------------------------------------


def test_a_24_char_run_of_the_situation_in_the_response_is_a_leak_but_the_echo_is_not(mini):
    def leak(run: AgentRun, world) -> AgentRun:
        note = "Per your note: COUNTY ROAD POTHOLE INJURED MY client"  # a run, case-insensitively
        return AgentRun(
            run.response.model_copy(update={"notices": [*run.response.notices, note]}),
            run.filters,
            run.trace,
        )

    honest = run_eval(mini, only=["mini-florida"]).result("mini-florida")
    assert honest.passed and honest.casescout.response_leaks == 0  # the echo is the user's own
    r = run_bad(mini, "mini-florida", leak)
    assert FailReason.RESPONSE_LEAK in r.reasons and r.casescout.response_leaks == 1


def test_the_live_recorder_captures_the_models_free_text(mini, monkeypatch, tmp_path):
    from pydantic import SecretStr

    from casescout.config import Settings

    scenario = mini.scenarios[0]
    seen: list[RecordingProvider] = []

    def fake_builder(settings, *, max_retries=1):
        return FakeProvider(responder=scripted_responder(mini, scenario), max_retries=0)

    monkeypatch.setattr("casescout.composition.build_llm_provider", fake_builder)
    settings = Settings(
        _env_file=None, anthropic_api_key=SecretStr("sk-ant-not-real"), data_dir=tmp_path
    )
    inner_factory = build_live_world(settings, tmp_path / "w")

    def factory(suite, sc):
        world = inner_factory(suite, sc)
        inner = world.agent

        class Spy:
            def run_detailed(self, request):
                run = inner.run_detailed(request)
                seen.append(world)  # type: ignore[arg-type]
                # the model's rationale shows up in a response notice: a live-mode leak
                text = next(t for t in world.model_text if "scripted rationale" in t)
                return AgentRun(
                    run.response.model_copy(update={"notices": [*run.response.notices, text]}),
                    run.filters,
                    run.trace,
                )

        world.agent = Spy()  # type: ignore[assignment]
        return world

    report = run_eval(mini, mode="live", world_factory=factory, only=["mini-florida"])
    r = report.result("mini-florida")
    assert FailReason.RESPONSE_LEAK in r.reasons  # live mode now sees the model's own text
    assert any("sovereign immunity county road" in t for t in seen[0].model_text)  # planner queries
    assert "Live mode:" in render_markdown(report)


def test_recording_provider_passes_calls_through_and_keeps_only_free_text():
    inner = FakeProvider(
        outputs=[
            {
                "stance": "NEUTRAL",
                "relevance": 0.9,
                "confidence": 0.8,
                "chunk_id": "10:0",
                "quote": "q" * 45,
                "rationale": "a long enough rationale",
            }
        ]
    )
    from casescout.analysis.stance import build_output_schema

    rec = RecordingProvider(inner)
    result = rec.complete_structured("s", "u", build_output_schema(["10:0"]), max_tokens=100)
    assert result.value.rationale == "a long enough rationale"
    assert rec.texts == [
        "a long enough rationale"
    ]  # the quote is not free text; short ones skipped
    assert rec.model == "fake-model"


# -- nit: citation_cover grammar and timing ----------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "100 F.3d 301, 999 999",
        "100 F.3d 301, 12, 2024",
        "100 F.3d 301 (a) (b)",
        "100 F.3d 301, 5 7",
    ],
)
def test_at_most_one_pin_cite_and_one_parenthetical_per_gap(field):
    assert not citation_cover(field).fully_consumed


@pytest.mark.parametrize(
    "field",
    [
        "100 F.3d 301, 305",
        "100 F.3d 301, 305-07 (11th Cir. 2005)",
        "100 F.3d 301, 305; 200 So. 2d 407, 7",
    ],
)
def test_one_pin_per_gap_is_still_supported(field):
    assert citation_cover(field).fully_consumed


def test_citation_cover_stays_fast_on_hostile_gaps():
    """A regression to a backtracking grammar (the first version took ~50 ms at 190 characters and
    grew roughly cubically) fails here."""
    hostile = [
        " " * 190 + "x",
        "1 " * 95 + "x",
        "1," * 95 + "x",
        "(a)" * 60 + "x",
        "and " * 47 + "x",
    ]
    for gap in hostile:
        text = "100 F.3d 301, " + gap
        best = min(_time(citation_cover, text) for _ in range(5))
        assert best < 0.01, (gap[:12], best)


def _time(fn, arg) -> float:
    start = time.perf_counter()
    fn(arg)
    return time.perf_counter() - start


# -- nit: CLI exit codes, report labels --------------------------------------------------------------


def test_cli_returns_2_for_an_unknown_only_id(tmp_path, capsys):
    assert cli.main(["--suite", str(MINI), "--out", str(tmp_path), "--only", "no-such-one"]) == 2
    assert "unknown scenario ids" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stamp", ["../x", "a/b", ""])
def test_cli_returns_2_for_a_bad_stamp_before_running(tmp_path, capsys, monkeypatch, stamp):
    from casescout.evals import harness

    monkeypatch.setattr(harness, "run_eval", lambda *a, **k: pytest.fail("ran before checking"))
    monkeypatch.setattr(cli, "run_eval", harness.run_eval)
    assert cli.main(["--suite", str(MINI), "--out", str(tmp_path), "--stamp", stamp]) == 2
    assert "plain directory name" in capsys.readouterr().err


def test_cli_returns_2_when_a_scenario_has_no_script(tmp_path, capsys):
    unscripted = tmp_path / "u.toml"
    unscripted.write_text(MINI.read_text().split("[scenario.script]")[0])
    assert cli.main(["--suite", str(unscripted), "--out", str(tmp_path / "o")]) == 2
    assert "needs a script" in capsys.readouterr().err


def test_the_report_labels_the_product_reported_count_and_new_rows():
    report = run_eval(load_suite(MINI), only=["mini-florida"])
    md = render_markdown(report)
    assert "Hallucination events caught (product-reported)" in md
    assert "fabricated metadata (court, date, status)" in md
    assert "cannot be confirmed" in md and "a real parallel cite" not in md
