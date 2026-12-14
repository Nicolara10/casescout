"""CaseScout offline demo: one research query, end to end, with NO key and NO network.

    .venv/bin/python scripts/demo.py                  # readable summary
    .venv/bin/python scripts/demo.py --json           # the full ResearchResponse as JSON
    .venv/bin/python scripts/demo.py --forum none     # no court selected: no "binding" claim
    .venv/bin/python scripts/demo.py --list           # the scenarios you can pick

It builds the SAME tiny synthetic world the eval suite uses (``suites/corpus.toml``: invented cases,
invented citations, nothing here is real law), then runs the REAL agent pipeline (plan, retrieve,
expand, classify, rank, verify, assemble) against it. The only fake parts are the model (a scripted
``FakeProvider``) and the sources (recorded, never networked). What you see is the product's real
output shape, produced offline.

It is not a legal-research result: the cases are synthetic and the "model" is a script.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

from casescout.agent import ResearchRequest
from casescout.domain import DISCLAIMER, ForumChoice, RankedCase, ResearchResponse
from casescout.evals.__main__ import DEFAULT_SUITE
from casescout.evals.suite import SuiteError, load_suite
from casescout.evals.world import build_offline_world

DEFAULT_SCENARIO = "fl-sovereign-immunity-road"
DEFAULT_FORUM = ForumChoice.FL_DCA_5.value
WIDTH = 96


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(
        text, width=WIDTH, initial_indent=indent, subsequent_indent=indent, break_long_words=False
    )


def _card(item: RankedCase) -> list[str]:
    case = item.case
    cites = "; ".join(f"{c.volume} {c.reporter} {c.page}" for c in case.citations)
    lines = [
        f"  - {case.case_name}  ({cites}; {case.court_id}, {case.date_filed})",
        _wrap(f"Verified excerpt: “{item.excerpt.span.text}”", "      "),
        _wrap(item.assessment.note, "      "),
        _wrap(f"Authority: {item.authority_note}", "      "),
        f"      Binding: {item.binding.status.value}   Good-law heuristic: {item.good_law.status.value}",
    ]
    return lines


def render(response: ResearchResponse) -> str:
    out = ["", f"NOT LEGAL ADVICE. {DISCLAIMER}", ""]
    forum = response.issue.forum
    out.append(
        f"Issue: law_type={response.issue.law_type.value} user_side={response.issue.user_side.value}"
        f" forum_provenance={response.issue.forum_provenance.value}"
        f" forum={forum.system.value if forum.system else 'unspecified'}"
    )
    for title, items in (
        ("May help you (model-assessed)", response.supporting),
        ("Opposing side may cite (model-assessed)", response.opposing),
    ):
        out += ["", f"{title}: {len(items)}"]
        for item in items[:3]:
            out += _card(item)
        if len(items) > 3:
            out.append(f"  ... and {len(items) - 3} more (use --json for everything)")
    if response.unclassified_candidates:
        out += [
            "",
            f"Candidates with no classified passage: {len(response.unclassified_candidates)}",
        ]
    for notice in response.notices:
        out += ["", _wrap(f"Notice: {notice}", "  ")]
    out += [
        "",
        f"Verification: {response.verification.model_dump(mode='json')}",
        f"Usage: {response.usage.model_dump(mode='json')}",
        "",
        "Synthetic cases and a scripted model: this shows the output shape, not real law.",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/demo.py", description=__doc__.split("\n")[0])
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, help="a scenario id in the suite")
    parser.add_argument(
        "--forum",
        default=DEFAULT_FORUM,
        help="the court you are in (a ForumChoice such as FL_SUPREME or FED_CA11), or 'none'",
    )
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--json", action="store_true", help="print the full ResearchResponse JSON")
    parser.add_argument("--list", action="store_true", help="list scenario ids and exit")
    args = parser.parse_args(argv)

    try:
        suite = load_suite(args.suite)
    except (SuiteError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    scenarios = {s.id: s for s in suite.scenarios}
    if args.list:
        for sid in scenarios:
            print(sid)
        return 0
    scenario = scenarios.get(args.scenario)
    if scenario is None:
        print(f"error: unknown scenario {args.scenario!r}; try --list", file=sys.stderr)
        return 2
    try:
        forum = None if args.forum.lower() == "none" else ForumChoice(args.forum)
    except ValueError:
        choices = ", ".join(f.value for f in ForumChoice)
        print(
            f"error: unknown --forum {args.forum!r}; choose one of: {choices}, none",
            file=sys.stderr,
        )
        return 2

    world = build_offline_world()(suite, scenario)
    try:
        response = world.agent.run(ResearchRequest(scenario.situation, scenario.side, forum))
    finally:
        world.close()
    print(response.model_dump_json(indent=2) if args.json else render(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
