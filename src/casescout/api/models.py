"""Request bodies. Lengths are enforced here (422), never by truncating (ARCHITECTURE §9)."""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from casescout.domain.issues import USER_INPUT_MAX_CHARS

SIDE_MAX_CHARS: Final = 200
# Largest body we will read: 4000 chars at up to 6 bytes each (JSON \uXXXX escapes) + the side +
# JSON framing. Anything bigger is rejected before it is parsed.
MAX_BODY_BYTES: Final = 64 * 1024


class ResearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    situation: str = Field(min_length=1, max_length=USER_INPUT_MAX_CHARS)
    side: str = Field(default="", max_length=SIDE_MAX_CHARS)

    @field_validator("situation")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("blank")
        return value
