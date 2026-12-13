"""Write ``data/evals/<timestamp>/report.{json,md}`` (ARCHITECTURE §14).

``report.json`` is the machine form (stable: sorted keys, 2-space indent). ``report.md`` is the
human scorecard: a verdict, a per-scenario pass/fail table, the pooled metric table and the
CaseScout-versus-baseline contrast, then failure detail. Both are pure functions of the
:class:`~casescout.evals.harness.EvalReport`, so equal reports give byte-equal files.

The directory name is injectable (``stamp``) for deterministic tests; by default it is the report's
own ``started_at`` rendered as ``YYYYMMDDTHHMMSSZ``. Generated reports are not committed
(``data/`` is git-ignored).
"""

from __future__ import annotations

import re
from pathlib import Path

from casescout.evals.harness import EvalReport
from casescout.evals.metrics import ScenarioResult, dumps

_STAMP = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_.-]{0,63}$")

BASELINE_NOTES = (
    "The baseline classifier is deliberately STRICT, so these counts lean against the baseline "
    "(they flatter CaseScout) in known ways, shown as sub-counts: `short_name_mismatch` "
    "(an abbreviated Bluebook name counted as an unknown name), `partial_index` (a parallel "
    "cite the store cannot index, so it cannot be confirmed, counted as a nonexistent citation), `separate_writing` / "
    "`non_court_text` (real text that is not the court's, counted as dissent-sourced) and "
    "`court_scope` / `date_range` (why an item was out of jurisdiction, against the filters the "
    "agent actually applied)."
)


def check_stamp(name: str) -> None:
    """Raise ``ValueError`` unless ``name`` is a plain directory name."""
    if not _STAMP.fullmatch(name) or name in {".", ".."}:
        raise ValueError("stamp must be a plain directory name")


def stamp_for(report: EvalReport) -> str:
    """``2026-12-13T10:20:30Z`` -> ``20261213T102030Z``."""
    return re.sub(r"[-:]", "", report.started_at)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float) -> str:
    return f"{value:.3f}"


def _mark(result: ScenarioResult) -> str:
    return "PASS" if result.passed else "FAIL"


def render_markdown(report: EvalReport) -> str:
    t, b = report.totals, report.baseline_totals
    lines = [
        f"# CaseScout eval report: `{report.suite}`",
        "",
        f"- Verdict: **{'PASS' if report.passed else 'FAIL'}** "
        f"({t.passed}/{t.scenarios} scenarios passed)",
        f"- Mode: `{report.mode}`  |  Suite file: `{report.source or 'n/a'}`  |  "
        f"Started: `{report.started_at}`",
        f"- Citation index: {report.index.indexed} registry cites indexed across "
        f"{report.index.clusters_checked} clusters; gaps: {len(report.index.gaps)}; "
        f"unindexable by design: {len(report.index.unindexable)}",
        "",
        "## Scenarios",
        "",
        "| Scenario | Category | Result | Shown | Fabricated | Filter viol. | Attributed "
        "| Both sides | Recall@10 | Halluc. | Leaks (out/resp) | Calls | Tokens (in/out) "
        "| Latency s |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: "
        "| ---: |",
    ]
    for r in report.scenarios:
        c = r.casescout
        both = "n/a" if not c.both_sides_applicable else ("yes" if c.both_sides_met else "NO")
        attributed = f"{c.passages_attributed}/{c.passages_checked}"
        lines.append(
            f"| `{r.id}` | {r.category} | {_mark(r)} | {c.shown} | {c.fabricated_items} "
            f"| {c.filter_violations} | {attributed} | {both} | {_pct(c.recall_at_10)} "
            f"| {c.hallucination_events} | {c.outbound_leaks}/{c.response_leaks} | {c.llm_calls} "
            f"| {c.input_tokens}/{c.output_tokens} | {_num(c.latency_seconds)} |"
        )

    lines += [
        "",
        "## Metrics (CaseScout, pooled)",
        "",
        "| Metric | Value | Requirement |",
        "| --- | ---: | --- |",
        f"| Authorities shown (ranked + unclassified) | {t.shown} + {t.unclassified} | |",
        f"| Fabricated authority rate | {_pct(t.fabricated_rate)} ({t.fabricated_items}) | 0 |",
        f"| - fabricated citations | {t.fabricated_citations} | 0 |",
        f"| - fabricated names | {t.fabricated_names} | 0 |",
        f"| - fabricated metadata (court, date, status) | {t.fabricated_metadata} | 0 |",
        f"| - fabricated quotes | {t.fabricated_quotes} | 0 |",
        f"| Filter violations | {t.filter_violations} | 0 |",
        f"| Passage attribution rate | {_pct(t.attribution_rate)} | 100% |",
        f"| Both-sides rate | {_pct(t.both_sides_rate)} | per scenario |",
        f"| Mean recall@10 (gold scenarios) | {_pct(t.mean_recall_at_10)} | per scenario |",
        f"| Hallucination events caught (product-reported) | {t.hallucination_events} "
        "| informational; `min_hallucination_events` is a floor on the product's own count |",
        f"| Outbound leaks | {t.outbound_leaks} | 0 |",
        f"| Response leaks | {t.response_leaks} | 0 |",
        f"| Outbound requests recorded | {t.outbound_requests} | |",
        f"| LLM calls | {t.llm_calls} | |",
        f"| Tokens in / out | {t.input_tokens} / {t.output_tokens} | |",
        f"| Latency total / max (s) | {_num(t.latency_total_seconds)} / "
        f"{_num(t.latency_max_seconds)} | |",
        "",
        "## CaseScout vs naive baseline",
        "",
        f"The baseline ran in {b.scenarios} of {t.scenarios} scenarios (same corpus and embedder, "
        "semantic top-10, no filters, one call).",
        "",
        "| Metric | CaseScout | Baseline |",
        "| --- | ---: | ---: |",
        f"| Authorities listed | {t.shown + t.unclassified} | {b.items_total} |",
        f"| Verified against the store | {t.shown + t.unclassified - t.fabricated_items} | {b.verified} |",
        f"| Fabricated authority rate | {_pct(t.fabricated_rate)} | {_pct(b.fabricated_rate)} |",
        f"| - citations | {t.fabricated_citations} | {b.fabricated_citations} |",
        f"| - names | {t.fabricated_names} | {b.fabricated_names} |",
        f"| - quotes | {t.fabricated_quotes} | {b.fabricated_quotes} |",
        f"| Mean recall@10 (gold scenarios) | {_pct(t.mean_recall_at_10)} "
        f"| {_pct(b.mean_recall_at_10)} |",
        f"| LLM calls | {t.llm_calls} | {b.llm_calls} |",
        f"| Tokens in / out | {t.input_tokens} / {t.output_tokens} "
        f"| {b.input_tokens} / {b.output_tokens} |",
        "",
        "Baseline failures by category (an item is counted once, in the first category it fails):",
        "",
        "| Category | Items |",
        "| --- | ---: |",
        *[f"| {k} | {v} |" for k, v in b.failure_counts.items()],
        "",
        "Sub-counts (explain the categories above; they do not add to them):",
        "",
        "| Sub-count | Items |",
        "| --- | ---: |",
        *[f"| {k} | {v} |" for k, v in b.sub_counts.items()],
        "",
        BASELINE_NOTES,
    ]

    if report.mode == "live":
        lines += [
            "",
            "Live mode: the model's free text (rationale, planner queries) is recorded from its own "
            "calls and checked against the response; outbound requests come from recorded "
            "transports only (no real source calls).",
        ]
    failed = [r for r in report.scenarios if not r.passed]
    lines += ["", "## Failures", ""]
    if not failed and report.index.complete:
        lines.append("None.")
    for r in failed:
        reasons = ", ".join(x.value for x in r.reasons) or "none"
        extra = f" (error: `{r.error}`)" if r.error else ""
        lines.append(f"- `{r.id}`: {reasons}{extra}")
        if r.casescout.violating_clusters:
            lines.append(f"  - clusters outside the filters: {r.casescout.violating_clusters}")
    if not report.index.complete:
        lines.append(f"- citation index gaps: {', '.join(report.index.gaps)}")
    skipped = [r for r in report.scenarios if r.baseline is None]
    if skipped:
        lines += ["", f"No baseline contrast in: {', '.join(f'`{r.id}`' for r in skipped)}."]
    broken = [r for r in report.scenarios if r.baseline_error]
    if broken:
        lines += [
            "",
            "Baseline could not be measured in: "
            + ", ".join(f"`{r.id}` ({r.baseline_error})" for r in broken)
            + ".",
        ]
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, root: str | Path, *, stamp: str | None = None) -> Path:
    """Write ``<root>/<stamp>/report.json`` and ``report.md``; return the directory.

    ``stamp`` must be a plain name (letters, digits, ``_ . -``): it becomes a directory name and is
    never allowed to name a path."""
    name = stamp if stamp is not None else stamp_for(report)
    check_stamp(name)
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(dumps(report), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return out


__all__ = ["BASELINE_NOTES", "render_markdown", "stamp_for", "write_report"]
