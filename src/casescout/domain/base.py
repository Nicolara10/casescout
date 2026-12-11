"""Shared pydantic base classes and small field types for the domain models."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from casescout.domain.vocab import TERM_ID_PATTERN

# Fixed, enum-keyed message text (§8.1). A plain string for now.
# TODO(Step 12): make this a distinct type so a bare ``str`` can never be returned (§8.1 schema walk).
TemplateText = str

# A vocabulary term id validated by shape, so area_terms can never carry free text.
TermIdField = Annotated[str, StringConstraints(pattern=f"^{TERM_ID_PATTERN}$")]

UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveId = Annotated[int, Field(gt=0)]
FlDistrict = Annotated[int, Field(ge=1, le=6)]


class DomainModel(BaseModel):
    """Mutable-by-default schema that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid")


class FrozenDomainModel(DomainModel):
    """Immutable value object."""

    model_config = ConfigDict(extra="forbid", frozen=True)
