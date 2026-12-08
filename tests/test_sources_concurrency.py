"""Two real processes race for the last budget slot; exactly one may be admitted."""

import subprocess
import sys
import textwrap
import time

import pytest

from casescout.sources import ApiBudget, BudgetLimits, Priority
from casescout.sources.budget import CL_API, CL_LOOKUP

WORKER = textwrap.dedent("""
    import sys, time
    from casescout.sources import ApiBudget, BudgetExhausted, BudgetLimits, Priority
    from casescout.sources.budget import CL_API, CL_LOOKUP, Charge

    path, start_at, per_minute, lookup_limit, cost = sys.argv[1:6]
    budget = ApiBudget(
        path,
        BudgetLimits(per_minute=int(per_minute), lookup_per_minute=int(lookup_limit),
                     query_max_wait=0.0),
    )
    charges = [Charge(CL_API, 1), Charge(CL_LOOKUP, int(cost))]
    while time.time() < float(start_at):
        pass
    try:
        budget.acquire(charges, Priority.QUERY)
        print("OK")
    except BudgetExhausted as exc:
        print("EXHAUSTED", exc.window)
    """)


def race(tmp_path, workers, per_minute, lookup_limit, cost):
    path = tmp_path / "shared.sqlite3"
    ApiBudget(path)  # create schema once
    start_at = time.time() + 2.5  # processes import first, then fire together
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER, str(path), str(start_at), str(per_minute),
             str(lookup_limit), str(cost)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(workers)
    ]  # fmt: skip
    outputs = []
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
        outputs.append(out.strip())
    return path, outputs


@pytest.mark.parametrize(
    ("per_minute", "lookup_limit", "cost", "why"),
    [
        (1, 60, 5, "last ordinary slot"),
        (10, 5, 5, "last lookup capacity (ordinary has room)"),
    ],
)
def test_only_one_process_gets_the_last_slot_and_losers_spend_nothing(
    tmp_path, per_minute, lookup_limit, cost, why
):
    path, outputs = race(tmp_path, 4, per_minute, lookup_limit, cost)
    assert outputs.count("OK") == 1, (why, outputs)
    assert all(o.startswith("EXHAUSTED") for o in outputs if o != "OK")
    budget = ApiBudget(path, BudgetLimits(per_minute=per_minute, lookup_per_minute=lookup_limit))
    # The winner took exactly one ordinary slot and `cost` citations; losers took neither.
    assert budget.remaining(CL_API, Priority.QUERY)["minute"] == per_minute - 1
    assert budget.remaining(CL_LOOKUP, Priority.QUERY)["minute"] == lookup_limit - cost
