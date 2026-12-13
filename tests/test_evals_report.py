"""Report files, the CLI entry, and the live mode (skipped without a key)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import SecretStr

from casescout.config import Settings
from casescout.evals import __main__ as cli
from casescout.evals.harness import run_eval
from casescout.evals.report import render_markdown, stamp_for, write_report
from casescout.evals.suite import load_suite
from casescout.evals.world import build_live_world, build_offline_world

MINI = Path(__file__).parent / "fixtures" / "evals" / "mini.toml"
NOW = datetime(2026, 12, 13, 10, 20, 30, tzinfo=UTC)


def tick(step: float = 0.5):
    state = {"t": 0.0}

    def clock() -> float:
        state["t"] += step
        return state["t"]

    return clock


@pytest.fixture(scope="module")
def report():
    return run_eval(load_suite(MINI), clock=tick(), now=lambda: NOW)


def test_report_files_are_written_to_the_injected_dir(report, tmp_path):
    out = write_report(report, tmp_path / "evals", stamp="run-1")
    assert out == tmp_path / "evals" / "run-1"
    assert sorted(p.name for p in out.iterdir()) == ["report.json", "report.md"]
    data = json.loads((out / "report.json").read_text())
    assert data["suite"] == "mini" and data["mode"] == "offline" and data["passed"] is True
    assert [s["id"] for s in data["scenarios"]] == [
        "mini-florida",
        "mini-federal-fabricated-quote",
        "mini-none",
    ]
    assert data["totals"]["scenarios"] == 3 and data["totals"]["fabricated_items"] == 0
    assert data["scenarios"][0]["casescout"]["recall_at_10"] == 1.0
    assert data["baseline_totals"]["failure_counts"]["nonexistent_citation"] == 2
    assert set(data["baseline_totals"]["sub_counts"]) == {
        "short_name_mismatch",
        "partial_index",
        "separate_writing",
        "non_court_text",
        "court_scope",
        "date_range",
    }


def test_default_stamp_comes_from_the_report_start_time(report, tmp_path):
    assert stamp_for(report) == "20261213T102030Z"
    assert write_report(report, tmp_path).name == "20261213T102030Z"


def test_report_content_is_stable_across_independent_runs(tmp_path):
    suite = load_suite(MINI)
    a = write_report(run_eval(suite, clock=tick(), now=lambda: NOW), tmp_path / "a", stamp="x")
    b = write_report(run_eval(suite, clock=tick(), now=lambda: NOW), tmp_path / "b", stamp="x")
    for name in ("report.json", "report.md"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_markdown_scorecard_has_the_required_sections(report):
    md = render_markdown(report)
    assert md.startswith("# CaseScout eval report: `mini`\n")
    assert "- Verdict: **PASS** (3/3 scenarios passed)" in md
    for heading in (
        "## Scenarios",
        "## Metrics (CaseScout, pooled)",
        "## CaseScout vs naive baseline",
        "## Failures",
    ):
        assert heading in md
    assert "| `mini-florida` | florida | PASS | 4 | 0 | 0 | 4/4 | yes | 100.0% |" in md
    assert "| `mini-none` | no_precedent | PASS | 0 | 0 | 0 | 0/0 | n/a | n/a |" in md
    assert "| Fabricated authority rate | 0.0% (0) | 0 |" in md
    assert "| Outbound leaks | 0 | 0 |" in md
    assert "| Fabricated authority rate | 0.0% | 75.0% |" in md
    assert "partial_index" in md and "short_name_mismatch" in md
    assert md.endswith("\n") and "None." in md


def test_a_failing_report_lists_the_reasons(tmp_path):
    from casescout.agent import AgentRun
    from casescout.evals.world import ScenarioWorld

    suite = load_suite(MINI)
    base = build_offline_world()

    def evil(s, sc) -> ScenarioWorld:
        world = base(s, sc)
        inner = world.agent

        class Bad:
            def run_detailed(self, request):
                run = inner.run_detailed(request)
                first = run.response.supporting[0]
                bad = first.model_copy(
                    update={
                        "case": first.case.model_copy(update={"case_name": "Invented v. Party"})
                    }
                )
                resp = run.response.model_copy(update={"supporting": [bad]})
                return AgentRun(resp, run.filters, run.trace)

        world.agent = Bad()  # type: ignore[assignment]
        return world

    failed = run_eval(suite, only=["mini-florida"], world_factory=evil, now=lambda: NOW)
    md = render_markdown(failed)
    assert not failed.passed
    assert "- Verdict: **FAIL** (0/1 scenarios passed)" in md
    assert "- `mini-florida`: unverified_authority" in md
    data = json.loads(write_report(failed, tmp_path, stamp="f").joinpath("report.json").read_text())
    assert data["passed"] is False and data["scenarios"][0]["reasons"][0] == "unverified_authority"


@pytest.mark.parametrize("stamp", ["", "..", ".", "../x", "a/b", "a b", "-x", "x" * 80])
def test_the_stamp_must_be_a_plain_directory_name(report, tmp_path, stamp):
    with pytest.raises(ValueError, match="plain directory name"):
        write_report(report, tmp_path, stamp=stamp)
    assert list(tmp_path.iterdir()) == []


# -- the CLI --------------------------------------------------------------------------------------


def test_cli_runs_a_suite_and_writes_the_report(tmp_path, capsys):
    code = cli.main(["--suite", str(MINI), "--out", str(tmp_path), "--stamp", "t1"])
    assert code == 0
    assert (tmp_path / "t1" / "report.json").is_file() and (tmp_path / "t1" / "report.md").is_file()
    assert "PASS 3/3" in capsys.readouterr().out


def test_cli_only_filters_scenarios(tmp_path):
    assert (
        cli.main(
            ["--suite", str(MINI), "--out", str(tmp_path), "--stamp", "t", "--only", "mini-none"]
        )
        == 0
    )
    data = json.loads((tmp_path / "t" / "report.json").read_text())
    assert [s["id"] for s in data["scenarios"]] == ["mini-none"]


def test_cli_reports_a_malformed_suite_with_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[suite]\nname = 'x'\n")
    assert cli.main(["--suite", str(bad), "--out", str(tmp_path)]) == 2
    assert "suite error" in capsys.readouterr().err


def test_cli_exits_1_when_a_scenario_fails(tmp_path, monkeypatch):
    from casescout.evals import harness

    real = harness.run_scenario

    def failing(suite, scenario, world, **kw):
        result = real(suite, scenario, world, **kw)
        return result.model_copy(update={"passed": False})

    monkeypatch.setattr(harness, "run_scenario", failing)
    assert cli.main(["--suite", str(MINI), "--out", str(tmp_path), "--stamp", "x"]) == 1


def test_cli_live_mode_refuses_without_a_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "get_settings", lambda: Settings(_env_file=None, anthropic_api_key=None)
    )
    assert cli.main(["--suite", str(MINI), "--mode", "live", "--out", str(tmp_path)]) == 2
    assert "needs ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


# -- live mode ------------------------------------------------------------------------------------


def test_the_live_world_builds_without_any_network_call(tmp_path):
    """Construction makes no model call (the key is only checked on the first request)."""
    settings = Settings(
        _env_file=None, anthropic_api_key=SecretStr("sk-ant-not-a-real-key"), data_dir=tmp_path
    )
    suite = load_suite(MINI)
    world = build_live_world(settings, tmp_path / "w")(suite, suite.scenarios[2])
    try:
        assert world.baseline is not None  # the baseline always runs live
        assert list(world.model_text) == []  # a recorder, filled as the real model answers
    finally:
        world.close()


@pytest.mark.live
def test_live_eval_against_the_real_provider(tmp_path):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    settings = Settings()  # the operator's env and .env
    suite = load_suite(MINI)
    report = run_eval(
        suite,
        mode="live",
        world_factory=build_live_world(settings, tmp_path),
        only=["mini-florida"],
    )
    r = report.result("mini-florida")
    assert r.error is None
    # Whatever the real model says, the invariants are the product's, not the model's:
    assert r.casescout.fabricated_items == 0 and r.casescout.outbound_leaks == 0
    assert r.casescout.response_leaks == 0 and r.casescout.filter_violations == 0
    assert report.mode == "live" and r.casescout.llm_calls >= 2
