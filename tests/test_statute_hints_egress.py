"""Step 18a: planner ``statute_hints`` change neither WHICH statutes are requested nor the ORDER of
the requests (they used to break ties among equally frequent statutes, so a model-written string
could reorder the outbound sequence). Only corpus-cited ``(title, section)`` pairs go out."""

from __future__ import annotations

import pytest

from agent_helpers import ISSUE_PLAN, SITUATION, build, scripted_responder
from casescout.agent import ResearchRequest
from casescout.llm import FakeProvider
from test_agent_safety import cite_in_case_one

REQUEST = ResearchRequest(SITUATION, "PLAINTIFF")
# Case 1 cites 42 U.S.C. § 1983 once; these add 28 U.S.C. § 1331 and 18 U.S.C. § 242 once each, so
# all three are tied on frequency and only the tie-break decides the order.
EXTRA = "See also 28 U.S.C. § 1331 and 18 U.S.C. § 242."


def outbound_order(tmp_path, hints):
    plan = {**ISSUE_PLAN, "statute_hints": hints}
    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(plan=plan)))
    cite_in_case_one(world, EXTRA)
    world.agent.run(REQUEST)
    return world.govinfo.calls


def test_the_outbound_order_is_the_same_whatever_the_planner_hints(tmp_path):
    baseline = outbound_order(tmp_path / "none", [])
    assert baseline == [(18, "242"), (28, "1331"), (42, "1983")]  # by (title, section) on ties
    for i, hints in enumerate(
        [
            ["42 U.S.C. § 1983"],  # used to float 42/1983 to the front
            ["28 U.S.C. § 1331", "42 U.S.C. § 1983"],
            ["18 U.S.C. § 242"],
        ]
    ):
        assert outbound_order(tmp_path / f"h{i}", hints) == baseline


@pytest.mark.parametrize("hint", ["10 U.S.C. § 999", "42 U.S.C. § 1983abc", "5 U.S.C. § 552"])
def test_a_hint_naming_a_statute_the_corpus_never_cites_is_never_requested(tmp_path, hint):
    calls = outbound_order(tmp_path, [hint])
    assert set(calls) == {(18, "242"), (28, "1331"), (42, "1983")}
