"""``run_eval(suite) -> EvalReport`` (ARCHITECTURE §3, §14).

For each scenario: build its world (seeded corpus + model + recorded sources), run CaseScout, score
it with :mod:`casescout.evals.metrics`, then run the naive baseline over the SAME corpus and
classify it against the filters the agent actually applied (the contrast). A scenario fails on
unverified authority, a leak, a filter violation, a missed expectation or an error; the harness
never softens a verifier, and an exception inside a scenario is a FAILED scenario (its class name
is recorded, never its message, which could hold user text).

``mode``: ``offline`` (default; CI) uses the scripted world (``evals.world.build_offline_world``);
``live`` takes a world factory built on the real provider (``build_live_world``). Neither touches
the network for sources.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from casescout.agent import ResearchRequest
from casescout.evals.failures import CompareLeak, build_report, guard_report
from casescout.evals.index_check import IndexCompleteness, check_index
from casescout.evals.metrics import (
    BaselineScore,
    BaselineTotals,
    CaseScoutScore,
    FailReason,
    ScenarioResult,
    Totals,
    baseline_totals_for,
    score_baseline,
    score_casescout,
    totals_for,
)
from casescout.evals.suite import Scenario, Suite
from casescout.evals.world import (
    ScenarioWorld,
    WorldFactory,
    build_offline_world,
    expected_citations,
)

Mode = Literal["offline", "live"]


class IndexSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    clusters_checked: int = 0
    indexed: int = 0
    gaps: list[str] = Field(default_factory=list)  # "cluster:citation:reason"
    unindexable: list[str] = Field(default_factory=list)  # "cluster:citation"
    complete: bool = True


class EvalReport(BaseModel):
    """Per-scenario results plus pooled totals and the CaseScout-vs-baseline contrast."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: str
    source: str = ""
    mode: Mode
    started_at: str
    scenarios: list[ScenarioResult]
    totals: Totals
    baseline_totals: BaselineTotals
    index: IndexSummary
    passed: bool

    def result(self, scenario_id: str) -> ScenarioResult:
        return next(r for r in self.scenarios if r.id == scenario_id)


def _index_summary(done: IndexCompleteness) -> IndexSummary:
    return IndexSummary(
        clusters_checked=done.clusters_checked,
        indexed=done.indexed,
        gaps=[f"{g.cluster_id}:{g.citation}:{g.reason.value}" for g in done.gaps],
        unindexable=[f"{c}:{cite}" for c, cite in done.unindexable],
        complete=done.complete,
    )


def run_scenario(
    suite: Suite,
    scenario: Scenario,
    world: ScenarioWorld,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> ScenarioResult:
    """Run and score ONE scenario in an already-built world (never raises for a product failure)."""
    request = ResearchRequest(scenario.situation, scenario.side)
    baseline_score: BaselineScore | None = None
    baseline_error: str | None = None
    try:
        started = clock()
        run = world.agent.run_detailed(request)
        latency = clock() - started
        score, reasons = score_casescout(
            scenario,
            run,
            world.store,
            outbound=list(world.outbound.requests),
            model_text=world.model_text,
            latency=latency,
        )
    except Exception as exc:  # noqa: BLE001 - any product failure is a FAILED scenario, not a crash
        return ScenarioResult(
            id=scenario.id,
            category=scenario.category.value,
            expect=scenario.expect.value,
            passed=False,
            reasons=[FailReason.ERROR],
            error=type(exc).__name__,
            casescout=CaseScoutScore(),
        )
    if world.baseline is not None:
        try:
            started = clock()
            brun = world.baseline.run(scenario.situation, scenario.side)
            base_latency = clock() - started
            report = build_report(brun.items, world.store, run.filters, brun.usage)
            guard_report(
                report, world.store
            )  # the baseline report must itself pass the no-leak guard
            baseline_score = score_baseline(scenario, report, latency=base_latency)
        except CompareLeak:
            reasons = [*reasons, FailReason.ERROR]
            baseline_error = "CompareLeak"
        except (
            Exception
        ) as exc:  # noqa: BLE001 - the contrast failing must not hide CaseScout's result
            baseline_error = type(exc).__name__
    return ScenarioResult(
        id=scenario.id,
        category=scenario.category.value,
        expect=scenario.expect.value,
        passed=not reasons,
        reasons=reasons,
        casescout=score,
        baseline=baseline_score,
        baseline_error=baseline_error,
    )


def run_eval(
    suite: Suite,
    *,
    mode: Mode = "offline",
    world_factory: WorldFactory | None = None,
    only: Sequence[str] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> EvalReport:
    """Run every scenario of ``suite`` (or just ``only``) and aggregate an :class:`EvalReport`.

    ``world_factory`` defaults to the offline scripted world; tests pass their own (e.g. one with
    a deliberately bad agent). ``clock`` and ``now`` are injectable for deterministic reports."""
    if world_factory is None:
        if mode != "offline":
            raise ValueError("live mode needs an explicit world factory (build_live_world)")
        suite.require_scripts()
        world_factory = build_offline_world()
    chosen = [s for s in suite.scenarios if only is None or s.id in set(only)]
    if only is not None and len(chosen) != len(set(only)):
        known = {s.id for s in suite.scenarios}
        raise ValueError(f"unknown scenario ids: {sorted(set(only) - known)}")
    started_at = now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    results: list[ScenarioResult] = []
    index: IndexSummary | None = None
    for scenario in chosen:
        world = world_factory(suite, scenario)
        try:
            if index is None:
                index = _index_summary(check_index(world.store, expected_citations(suite)))
            results.append(run_scenario(suite, scenario, world, clock=clock))
        finally:
            world.close()
    index = index or IndexSummary()
    return EvalReport(
        suite=suite.name,
        source=suite.source,
        mode=mode,
        started_at=started_at,
        scenarios=results,
        totals=totals_for(results),
        baseline_totals=baseline_totals_for(results),
        index=index,
        passed=bool(results) and all(r.passed for r in results) and index.complete,
    )
