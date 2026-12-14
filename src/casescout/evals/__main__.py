"""``python -m casescout.evals``: run a suite and write ``<out>/<timestamp>/report.{json,md}``.

The composition root of the eval harness (it may read ``config``). Thin on purpose: it parses
arguments, loads and validates the suite, calls ``run_eval`` and ``write_report``.

* default / ``--mode offline``: scripted model + seeded corpus + recorded HTTP. No key, no network.
* ``--mode live``: the real provider from ``Settings`` (needs ``ANTHROPIC_API_KEY``; it makes real,
  billed model calls, so it never runs by default and refuses without a key).

Exit status: 0 = every scenario passed AND the attribution gate holds, 1 = a scenario failed or a
dissent leaked, 2 = bad usage or malformed suite.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from casescout.config import SettingsError, get_settings
from casescout.evals.attribution import run_attribution_gate
from casescout.evals.harness import run_eval
from casescout.evals.report import check_stamp, write_report
from casescout.evals.suite import SuiteError, load_suite
from casescout.evals.world import build_live_world

DEFAULT_SUITE = Path(__file__).resolve().parents[3] / "suites" / "core.toml"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m casescout.evals", description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="suite TOML file")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--out", type=Path, default=None, help="report root (default data/evals)")
    parser.add_argument("--only", nargs="*", default=None, help="run only these scenario ids")
    parser.add_argument("--stamp", default=None, help="report directory name (default: timestamp)")
    args = parser.parse_args(argv)

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        if args.stamp is not None:
            check_stamp(args.stamp)  # before the run, so a bad name never wastes one
        suite = load_suite(args.suite)
    except (SuiteError, ValueError) as exc:
        print(f"suite error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.mode == "live":
            if settings.anthropic_api_key is None:
                print("live mode needs ANTHROPIC_API_KEY; refusing to run.", file=sys.stderr)
                return 2
            report = run_eval(
                suite, mode="live", world_factory=build_live_world(settings), only=args.only
            )
        else:
            report = run_eval(suite, only=args.only)
        out = write_report(report, args.out or settings.data_dir / "evals", stamp=args.stamp)
    except (SuiteError, ValueError) as exc:  # unknown --only id, bad --stamp, unscripted scenario
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{'PASS' if report.passed else 'FAIL'} {report.totals.passed}/{report.totals.scenarios}"
        f" -> {out}"
    )
    # The H2 attribution gate (Step 18c): zero non-authority text in any displayable span. It is a
    # precision gate and part of the exit status; its yield is reported, never gated.
    gate = run_attribution_gate()
    (out / "attribution.json").write_text(gate.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(gate.summary())
    return 0 if report.passed and gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
