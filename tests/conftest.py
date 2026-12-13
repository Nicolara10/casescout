"""Shared fixtures for the ``sources`` tests: fake clock, scripted HTTP server, client factory."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlencode

import httpx
import pytest

from casescout.sources import (
    ApiBudget,
    BudgetLimits,
    CourtListenerClient,
    HttpCache,
    Priority,
)

FIXTURES = Path(__file__).parent / "fixtures" / "courtlistener"
CL = "https://www.courtlistener.com/api/rest/v4"
# 40 alphanumerics, the shape of a real token but obviously synthetic.
TOKEN = "SYNTHETICTESTTOKEN0000000000000000000000"
T0 = 1_700_000_000.0


def load_fixture(name: str) -> object:
    return json.loads((FIXTURES / name).read_text())


def json_response(data: object, status: int = 200, headers: dict[str, str] | None = None):
    return httpx.Response(status, json=data, headers=headers)


def paged(fixture: str, cursor: str | None):
    """Responder serving a fixture page whose ``next`` preserves the request's own query."""

    def respond(request: httpx.Request) -> httpx.Response:
        page = load_fixture(fixture)
        if cursor is None:
            page["next"] = None
        else:
            params = {k: v for k, v in request.url.params.items() if k != "cursor"}
            page["next"] = f"{CL}{request.url.path.removeprefix('/api/rest/v4')}?" + urlencode(
                {**params, "cursor": cursor}
            )
        return json_response(page)

    return respond


class FakeClock:
    def __init__(self, start: float = T0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeServer:
    """Scripted ``httpx.MockTransport`` handler that records every request it receives.

    ``on(method, path, *responses)``: responses (``httpx.Response``, exception, or callable taking
    the request) are consumed in order; the last one repeats.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self._routes: dict[tuple[str, str], list[object]] = {}

    def on(self, method: str, path: str, *responses: object) -> None:
        self._routes[(method, path)] = list(responses)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self._routes.get((request.method, request.url.path))
        if not queue:
            return httpx.Response(500, text="unscripted")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(request)
        assert isinstance(item, httpx.Response)
        return httpx.Response(item.status_code, headers=item.headers, content=item.content)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


class Harness:
    def __init__(
        self, tmp_path: Path, limits: BudgetLimits, priority: Priority, token, **client_kwargs
    ) -> None:
        self.clock = FakeClock()
        self.server = FakeServer()
        self.cache = HttpCache(tmp_path / "cache.sqlite3", clock=self.clock)
        self.budget = ApiBudget(
            tmp_path / "budget.sqlite3",
            limits,
            clock=self.clock,
            sleep=self.clock.sleep,
            monotonic=self.clock,
        )
        self.client = CourtListenerClient.create(
            token=token,
            cache=self.cache,
            budget=self.budget,
            priority=priority,
            transport=self.server.transport,
            clock=self.clock,
            sleep=self.clock.sleep,
            **client_kwargs,
        )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_harness(tmp_path) -> Callable[..., Harness]:
    def factory(
        limits: BudgetLimits | None = None,
        priority: Priority = Priority.QUERY,
        token: str | None = TOKEN,
        **client_kwargs,
    ) -> Harness:
        return Harness(tmp_path, limits or BudgetLimits(), priority, token, **client_kwargs)

    return factory


GENEROUS = BudgetLimits(
    per_minute=100, per_hour=1000, per_day=10_000, query_reserve=0, lookup_per_minute=1000
)


@pytest.fixture
def h(make_harness) -> Harness:
    """Default harness: query priority, generous limits so tests focus on one thing."""
    return make_harness(GENEROUS)


@pytest.fixture(autouse=True)
def _restore_casescout_logger():
    """``create_app`` configures the ``casescout`` logger (own handler, propagate off): undo it so
    other tests' ``caplog`` (a root handler) keeps seeing ``casescout.*`` records."""
    import logging

    logger = logging.getLogger("casescout")
    saved = (logger.propagate, logger.level, list(logger.handlers))
    yield
    logger.propagate, logger.level = saved[0], saved[1]
    logger.handlers[:] = saved[2]
