"""Operator topic seeds: ``seeds.toml`` expands topic queries x court groups into search plans.

File shape::

    [court_groups]
    federal = ["scotus", "ca11", "flnd"]
    florida = ["fla", "fladistctapp"]

    [[seeds]]
    query = '"qualified immunity" AND "excessive force"'
    groups = ["federal"]
    max_pages = 1          # optional, 1-10 (20 hits per page, one API call each)

The ``ca5`` cutoff is not written here: ``plan_queries`` reads ``CourtInfo.filed_before`` from the
court registry and gives every court that has one its own query with ``filed_before`` set, so the
search itself asks only for pre-cutoff opinions (§6.1; ``mapping.scope_problem`` enforces it again
on every hit).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from importlib import resources
from pathlib import Path
from typing import Any

from casescout.domain import get_courts

MAX_PAGES_LIMIT = 10


class SeedError(ValueError):
    """``seeds.toml`` is malformed or names an unknown court or group."""


@dataclass(frozen=True, slots=True)
class Seed:
    query: str
    courts: tuple[str, ...]
    max_pages: int = 1

    @property
    def key(self) -> str:
        return self.query[:200]


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """One CourtListener search: a seed query over courts that share a date constraint."""

    seed: Seed
    courts: tuple[str, ...]
    filed_before: date | None  # inclusive upper bound sent to the API


def parse_seeds(data: Mapping[str, Any]) -> list[Seed]:
    registry = get_courts()
    groups_raw = data.get("court_groups")
    if not isinstance(groups_raw, Mapping) or not groups_raw:
        raise SeedError("seeds file needs a [court_groups] table")
    groups: dict[str, tuple[str, ...]] = {}
    for name, courts in groups_raw.items():
        if (
            not isinstance(courts, list)
            or not courts
            or not all(isinstance(c, str) for c in courts)
        ):
            raise SeedError(f"court group {name!r} must be a non-empty list of court ids")
        unknown = [c for c in courts if c not in registry]
        if unknown:
            raise SeedError(f"court group {name!r} has unknown courts: {unknown}")
        groups[name] = tuple(dict.fromkeys(courts))

    seeds: list[Seed] = []
    for index, raw in enumerate(data.get("seeds") or [], start=1):
        if not isinstance(raw, Mapping):
            raise SeedError(f"seed #{index} must be a table")
        query = raw.get("query")
        if not isinstance(query, str) or not query.strip():
            raise SeedError(f"seed #{index} needs a non-empty query")
        names = raw.get("groups")
        if not isinstance(names, list) or not names:
            raise SeedError(f"seed #{index} needs a non-empty groups list")
        missing = [n for n in names if n not in groups]
        if missing:
            raise SeedError(f"seed #{index} names unknown court groups: {missing}")
        pages = raw.get("max_pages", 1)
        if (
            isinstance(pages, bool)
            or not isinstance(pages, int)
            or not 1 <= pages <= MAX_PAGES_LIMIT
        ):
            raise SeedError(f"seed #{index} max_pages must be 1-{MAX_PAGES_LIMIT}")
        courts = tuple(dict.fromkeys(c for n in names for c in groups[n]))
        seeds.append(Seed(query=query.strip(), courts=courts, max_pages=pages))
    return seeds


def load_seeds(path: Path | str | None = None) -> list[Seed]:
    """Read seeds from ``path``, or the packaged starter ``seeds.toml`` when omitted."""
    try:
        if path is None:
            raw = resources.files("casescout.ingest").joinpath("seeds.toml").read_bytes()
        else:
            raw = Path(path).read_bytes()
        return parse_seeds(tomllib.loads(raw.decode("utf-8")))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise SeedError(f"seeds file is not valid TOML: {exc}") from exc


def plan_queries(seed: Seed) -> list[QueryPlan]:
    """Courts with no cutoff share one query; each court with a ``filed_before`` gets its own."""
    registry = get_courts()
    open_courts = tuple(c for c in seed.courts if registry[c].filed_before is None)
    plans = [QueryPlan(seed, open_courts, None)] if open_courts else []
    for court in seed.courts:
        cutoff = registry[court].filed_before
        if cutoff is not None:
            plans.append(QueryPlan(seed, (court,), cutoff - timedelta(days=1)))
    return plans
