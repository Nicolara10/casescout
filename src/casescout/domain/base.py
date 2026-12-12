"""Shared pydantic base classes and small field types for the domain models."""

from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from casescout.domain.templates import require_template_text
from casescout.domain.vocab import TERM_ID_PATTERN

# Fixed, enum-keyed message text (§8.1): validated against the template registry, so an LLM-authored
# string cannot be assigned to a TemplateText field (it fails validation; §8.6 test 6).
TemplateText = Annotated[str, AfterValidator(require_template_text)]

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
