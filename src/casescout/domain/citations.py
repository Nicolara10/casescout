"""Reporter-citation key used for Citation Lookup payloads (ARCHITECTURE §6.2, H7).

Only digits and a curated reporter abbreviation can be constructed, so prose (user text) can never
become an outbound Citation Lookup payload.
"""

from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel, ConfigDict, field_validator

# Exact reporter abbreviations (volume REPORTER page). Extend deliberately, not dynamically.
REPORTERS: Final[frozenset[str]] = frozenset(
    {
        "U.S.",
        "S. Ct.",
        "L. Ed.",
        "L. Ed. 2d",
        "F.",
        "F.2d",
        "F.3d",
        "F.4th",
        "F. Supp.",
        "F. Supp. 2d",
        "F. Supp. 3d",
        "F. App'x",
        "So.",
        "So. 2d",
        "So. 3d",
        "Fla.",
        "Fla. L. Weekly",
        "B.R.",
    }
)

_DIGITS = re.compile(r"[0-9]{1,5}")


class CitationKey(BaseModel):
    """``volume reporter page`` taken from stored opinions, never from user text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    volume: str
    reporter: str
    page: str

    @field_validator("volume", "page", mode="before")
    @classmethod
    def _digits(cls, value: object) -> str:
        text = str(value).strip() if isinstance(value, (str, int)) else ""
        if not _DIGITS.fullmatch(text):
            raise ValueError("volume and page must be 1-5 digits")
        return text

    @field_validator("reporter", mode="before")
    @classmethod
    def _reporter(cls, value: object) -> str:
        text = value.strip() if isinstance(value, str) else ""
        if text not in REPORTERS:
            raise ValueError("reporter is not a known reporter abbreviation")
        return text

    def __str__(self) -> str:
        return f"{self.volume} {self.reporter} {self.page}"
