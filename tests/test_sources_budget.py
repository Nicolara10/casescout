import pytest

from casescout.sources import ApiBudget, BudgetExhausted, BudgetLimits, Priority
from casescout.sources.budget import CL_API, CL_LOOKUP, Charge, WaitDeadline
from conftest import FakeClock

ORD = [Charge(CL_API, 1)]


@pytest.fixture
def make(tmp_path):
    def factory(clock: FakeClock, **limits) -> ApiBudget:
        return ApiBudget(
            tmp_path / "b.sqlite3",
            BudgetLimits(**limits),
            clock=clock,
            sleep=clock.sleep,
            monotonic=clock,
        )

    return factory


def spend(budget, n, priority=Priority.QUERY, charges=ORD):
    for _ in range(n):
        budget.acquire(charges, priority)


def test_minute_window_query_waits_within_15s(make, clock):
    b = make(clock)
    spend(b, 5)
    clock.advance(50)  # oldest call is 50s old: 10s until a slot frees
    b.acquire(ORD, Priority.QUERY)
    assert clock.sleeps == [10.0]


def test_query_raises_immediately_when_wait_exceeds_15s(make, clock):
    b = make(clock)
    spend(b, 5)
    clock.advance(10)  # 50s needed
    start = clock()
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, Priority.QUERY)
    assert clock() - start <= 15
    assert clock.sleeps == []
    assert info.value.retry_after == pytest.approx(50)
    assert info.value.window == "minute"
    assert info.value.wait_until is not None


def test_ingest_waits_on_minute_window(make, clock):
    b = make(clock)
    spend(b, 5, Priority.INGEST)
    b.acquire(ORD, Priority.INGEST)
    assert clock.sleeps == [60.0]


def test_ingest_waits_on_hour_window(make, clock):
    b = make(clock, per_minute=100, per_hour=50, per_day=125)
    spend(b, 50, Priority.INGEST)
    b.acquire(ORD, Priority.INGEST)
    assert clock.sleeps == [3600.0]


def test_query_gets_no_wait_past_hour_window(make, clock):
    b = make(clock, per_minute=100)
    spend(b, 50)
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, Priority.QUERY)
    assert info.value.window == "hour"


def test_ingest_stops_at_100_and_query_uses_reserve(make, clock):
    b = make(clock, per_minute=1000, per_hour=1000)
    spend(b, 100, Priority.INGEST)
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, Priority.INGEST)
    assert info.value.window == "day"
    assert clock.sleeps == []  # ingest does not wait out a day
    spend(b, 25, Priority.QUERY)  # the reserve
    with pytest.raises(BudgetExhausted):
        b.acquire(ORD, Priority.QUERY)
    assert b.remaining(CL_API, Priority.QUERY)["day"] == 0


def test_day_window_slides(make, clock):
    b = make(clock, per_minute=1000, per_hour=1000, per_day=10, query_reserve=0)
    spend(b, 10)
    clock.advance(86_401)
    b.acquire(ORD, Priority.QUERY)  # everything expired


def test_state_is_persisted_across_instances(make, tmp_path, clock):
    spend(make(clock), 5)
    again = ApiBudget(tmp_path / "b.sqlite3", clock=clock, sleep=clock.sleep)
    with pytest.raises(BudgetExhausted):
        again.acquire(ORD, Priority.QUERY)
    assert again.remaining()["minute"] == 0


# -- two buckets, atomicity ------------------------------------------------------------------


def lookup(n):
    return [Charge(CL_API, 1), Charge(CL_LOOKUP, n)]


def test_lookup_also_counts_against_the_ordinary_throttle(make, clock):
    b = make(clock)
    b.acquire(lookup(10), Priority.QUERY)
    assert b.remaining(CL_API)["minute"] == 4
    assert b.remaining(CL_LOOKUP)["minute"] == 50


def test_lookup_blocked_by_ordinary_bucket_spends_nothing(make, clock):
    b = make(clock)
    spend(b, 5)  # ordinary bucket full
    with pytest.raises(BudgetExhausted):
        b.acquire(lookup(10), Priority.QUERY)
    assert b.remaining(CL_LOOKUP)["minute"] == 60  # all-or-nothing


def test_lookup_blocked_by_lookup_bucket_spends_no_ordinary_slot(make, clock):
    b = make(clock)
    b.acquire(lookup(60), Priority.QUERY)
    with pytest.raises(BudgetExhausted):
        b.acquire(lookup(1), Priority.QUERY)
    assert b.remaining(CL_API)["minute"] == 4


def test_ordinary_calls_do_not_consume_lookup_bucket(make, clock):
    b = make(clock)
    spend(b, 5)
    assert b.remaining(CL_LOOKUP)["minute"] == 60


# -- validation -------------------------------------------------------------------------------


@pytest.mark.parametrize("cost", [0, -1, 1.5, True, "1"])
def test_cost_must_be_a_positive_int(make, clock, cost):
    with pytest.raises(ValueError):
        make(clock).acquire([Charge(CL_API, cost)], Priority.QUERY)


def test_empty_charges_rejected(make, clock):
    with pytest.raises(ValueError):
        make(clock).acquire([], Priority.QUERY)


def test_string_priorities_keep_ingest_out_of_query_reserve(make, clock):
    b = make(clock, per_day=2, query_reserve=1)
    assert b.acquire(ORD, "ingest")
    assert b.remaining(CL_API, "ingest")["day"] == 0
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, "ingest")
    assert info.value.window == "day" and clock.sleeps == []
    assert b.acquire(ORD, "query")


def test_budget_public_methods_reject_invalid_priority(make, clock):
    b = make(clock)
    with pytest.raises(ValueError):
        b.acquire(ORD, "invalid")
    with pytest.raises(ValueError):
        b.remaining(priority="invalid")
    assert b.remaining()["minute"] == 5


def test_cost_above_window_limit_never_admits(make, clock):
    b = make(clock)
    with pytest.raises(BudgetExhausted):
        b.acquire([Charge(CL_API, 1), Charge(CL_LOOKUP, 61)], Priority.INGEST)
    assert clock.sleeps == []
    assert b.remaining(CL_API)["minute"] == 5


@pytest.mark.parametrize(
    "bad",
    [
        {"per_minute": 0},
        {"per_hour": 0},
        {"per_day": 0},
        {"lookup_per_minute": 0},
        {"query_reserve": -1},
        {"query_reserve": 125},  # ingest would have zero allowance
        {"per_day": 10, "query_reserve": 10},
        {"query_max_wait": -1},
    ],
)
def test_limits_are_validated(bad):
    with pytest.raises(ValueError):
        BudgetLimits(**bad)


def test_zero_effective_ingest_allowance_does_not_admit(make, clock, monkeypatch):
    b = make(clock, per_day=2, query_reserve=1)
    # Defense in depth: even if limits were somehow mutated to leave ingest nothing, never admit.
    object.__setattr__(b.limits, "query_reserve", 2)
    with pytest.raises(BudgetExhausted):
        b.acquire(ORD, Priority.INGEST)
    assert b.remaining(CL_API, Priority.QUERY)["day"] == 2


def test_unknown_bucket_rejected(make, clock):
    with pytest.raises(ValueError):
        make(clock).acquire([Charge("elsewhere", 1)], Priority.QUERY)


# -- shared wait deadline ---------------------------------------------------------------------


def test_wait_deadline_is_shared_across_sleeps(clock):
    d = WaitDeadline(15, monotonic=clock, sleep=clock.sleep)
    d.sleep(6)
    d.sleep(6)
    with pytest.raises(BudgetExhausted) as info:
        d.sleep(6)  # 18 s total > 15 s
    assert info.value.window == "deadline"
    assert clock.sleeps == [6, 6]


def test_budget_waits_use_the_callers_shared_deadline(make, clock):
    b = make(clock)
    spend(b, 5)
    clock.advance(50)  # the next slot frees in 10 s

    mono = {"t": 0.0}  # a deadline that already spent 8 of its 15 s on earlier backoff
    spent = WaitDeadline(15, monotonic=lambda: mono["t"], sleep=clock.sleep)
    mono["t"] = 8.0
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, Priority.QUERY, spent)  # needs 10 s
    assert info.value.window == "minute"
    assert clock.sleeps == []
    b.acquire(ORD, Priority.QUERY, WaitDeadline(15, monotonic=clock, sleep=clock.sleep))
    assert clock.sleeps == [10.0]


# -- cooldowns --------------------------------------------------------------------------------


def test_cooldown_is_persisted_and_honored_by_another_instance(make, tmp_path, clock):
    a = make(clock)
    a.set_cooldown(CL_API, clock() + 7)
    other = ApiBudget(tmp_path / "b.sqlite3", clock=clock, sleep=clock.sleep, monotonic=clock)
    other.acquire(ORD, Priority.QUERY)
    assert clock.sleeps == [7.0]  # waited out within the query deadline


def test_long_cooldown_stops_a_query_immediately(make, clock):
    b = make(clock)
    b.set_cooldown(CL_API, clock() + 3000)
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, Priority.QUERY)
    assert info.value.window == "cooldown"
    assert clock.sleeps == []


def test_cooldown_keeps_the_later_instant(make, clock):
    b = make(clock)
    b.set_cooldown(CL_API, clock() + 100)
    b.set_cooldown(CL_API, clock() + 5)
    with pytest.raises(BudgetExhausted) as info:
        b.acquire(ORD, Priority.QUERY)
    assert info.value.retry_after == pytest.approx(100)


def test_cooldown_is_per_bucket(make, clock):
    b = make(clock)
    b.set_cooldown(CL_LOOKUP, clock() + 3000)
    b.acquire(ORD, Priority.QUERY)  # ordinary bucket unaffected
    with pytest.raises(BudgetExhausted):
        b.acquire(lookup(1), Priority.QUERY)


def test_ingest_waits_out_short_cooldown_but_stops_on_long(make, clock):
    b = make(clock)
    b.set_cooldown(CL_API, clock() + 30)
    b.acquire(ORD, Priority.INGEST)
    assert clock.sleeps == [30.0]
    b.set_cooldown(CL_API, clock() + 5000)
    with pytest.raises(BudgetExhausted):
        b.acquire(ORD, Priority.INGEST)


def test_release_returns_the_reservation(make, clock):
    b = make(clock)
    res = b.acquire(lookup(10), Priority.QUERY)
    b.release(res)
    assert b.remaining(CL_API)["minute"] == 5
    assert b.remaining(CL_LOOKUP)["minute"] == 60
