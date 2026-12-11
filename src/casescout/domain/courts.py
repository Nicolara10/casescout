"""Small in-scope court registry loaded from packaged TOML."""

from __future__ import annotations

import tomllib
from datetime import date
from functools import lru_cache
from importlib import resources
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict

from casescout.domain.enums import CourtLevel, CourtSystem


class CourtInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    system: CourtSystem
    level: CourtLevel
    filed_before: date | None = None


# Original name, kept so existing imports keep working.
CourtEntry = CourtInfo


@lru_cache
def get_courts() -> MappingProxyType[str, CourtInfo]:
    """Immutable ``court id -> CourtInfo`` mapping from the packaged ``courts.toml``."""
    raw = resources.files("casescout.domain").joinpath("courts.toml").read_bytes()
    courts = tomllib.loads(raw.decode("utf-8"))["courts"]
    return MappingProxyType({cid: CourtInfo(id=cid, **body) for cid, body in courts.items()})
