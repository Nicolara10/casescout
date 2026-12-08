"""Small in-scope court registry loaded from packaged TOML (Step 4 extends it)."""

from __future__ import annotations

import tomllib
from datetime import date
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CourtEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    system: Literal["FEDERAL", "FLORIDA"]
    level: Literal["SUPREME", "APPELLATE", "TRIAL"]
    filed_before: date | None = None


@lru_cache
def get_courts() -> MappingProxyType[str, CourtEntry]:
    """Immutable ``court id -> CourtEntry`` mapping from the packaged ``courts.toml``."""
    raw = resources.files("casescout.domain").joinpath("courts.toml").read_bytes()
    courts = tomllib.loads(raw.decode("utf-8"))["courts"]
    return MappingProxyType({cid: CourtEntry(id=cid, **body) for cid, body in courts.items()})
