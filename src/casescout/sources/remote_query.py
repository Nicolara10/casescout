"""``RemoteQuery``: the only thing ``CourtListenerClient.search`` accepts (H7, ARCHITECTURE §6.2).

Outbound search text can only come from one of three constructors:

* ``from_terms``: query-time; every term must be a key of the packaged vocabulary. The caller
  cannot supply a vocabulary.
* ``from_operator_seed``: ingest only. Needs an ``IngestCapability``, which only the ingest
  composition root should create (Step 4's architecture test enforces who may call ``issue()``).
* ``negative_treatment``: fixed phrase list plus a public opinion ID (``graph`` only).

The object stores *validated parts* (term IDs, courts, dates, seed text, opinion ID) and renders
the query string at the send boundary (``render()``), re-validating each time. ``replace``/copy
therefore cannot change the rendered text without passing validation again, and a ``replace`` that
turns a terms query into a seed query lacks the capability and is refused. (Python cannot stop
``object.__setattr__``; ``render()`` re-validating is the backstop.)
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from casescout.domain.courts import get_courts
from casescout.domain.vocab import TermId, get_vocab

_KEY = object()
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
MAX_TERMS = 8
MAX_COURTS = 20
MAX_SEED_LENGTH = 500

# §12.3 phrase list. Fixed: never extended from user or case text. CourtListener phrase search does
# not stem, so each verb is listed in every inflection courts use ("overruling", "receding from").
NEGATIVE_TREATMENT_PHRASES: tuple[str, ...] = (
    "overrule",
    "overrules",
    "overruled",
    "overruling",
    "recede from",
    "recedes from",
    "receded from",
    "receding from",
    "abrogate",
    "abrogates",
    "abrogated",
    "abrogating",
    "disapprove",
    "disapproves",
    "disapproved",
    "disapproving",
    "quash",
    "quashes",
    "quashed",
    "quashing",
    "vacate",
    "vacates",
    "vacated",
    "vacating",
    "reverse",
    "reverses",
    "reversed",
    "reversing",
    "superseded by statute",
)


class InvalidRemoteQuery(ValueError):
    """The query failed validation (non-vocab term, unknown court, bad dates, ...)."""


class UnknownTermError(InvalidRemoteQuery):
    """A term is not in the curated vocabulary."""


class IngestCapability:
    """Proof that the caller is the ingest composition root. Required for operator seed text."""

    __slots__ = ()

    def __init__(self, _key: object = None) -> None:
        if _key is not _KEY:
            raise TypeError("use IngestCapability.issue() from the ingest composition root")

    @classmethod
    def issue(cls) -> IngestCapability:
        """Call only from ``ingest/__main__`` (the composition root)."""
        return cls(_KEY)


Kind = Literal["terms", "seed", "treatment"]


@dataclass(frozen=True, slots=True)
class RemoteQuery:
    kind: Kind
    term_ids: tuple[TermId, ...] = ()
    courts: tuple[str, ...] = ()
    filed_after: date | None = None
    filed_before: date | None = None
    seed_text: str | None = None
    opinion_id: int | None = None
    _key: object = field(default=None, repr=False, compare=False)
    _cap: IngestCapability | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._key is not _KEY:
            raise TypeError(
                "construct with RemoteQuery.from_terms / from_operator_seed / negative_treatment"
            )
        self._validate()

    def _validate(self) -> None:
        """Re-run on every render: the rendered text depends only on validated parts."""
        courts = get_courts()
        if len(self.courts) > MAX_COURTS or any(
            not isinstance(c, str) or c not in courts for c in self.courts
        ):
            raise InvalidRemoteQuery("court id not in the court registry")
        for d in (self.filed_after, self.filed_before):
            if d is not None and not isinstance(d, date):
                raise InvalidRemoteQuery("dates must be date objects")
        if self.filed_after and self.filed_before and self.filed_after > self.filed_before:
            raise InvalidRemoteQuery("date range start is after its end")
        if self.kind == "terms":
            vocab = get_vocab()
            if not self.term_ids or len(self.term_ids) > MAX_TERMS:
                raise InvalidRemoteQuery(f"expected 1 to {MAX_TERMS} terms")
            unknown = [t for t in self.term_ids if not isinstance(t, str) or t not in vocab]
            if unknown:
                raise UnknownTermError(f"terms not in the curated vocabulary: {unknown}")
            if self.seed_text is not None or self.opinion_id is not None:
                raise InvalidRemoteQuery("terms query carries extra text")
        elif self.kind == "seed":
            if not isinstance(self._cap, IngestCapability):
                raise PermissionError("operator seed queries require the ingest capability")
            text = self.seed_text
            if (
                not isinstance(text, str)
                or not text.strip()
                or len(text) > MAX_SEED_LENGTH
                or _CONTROL.search(text)
                or self.term_ids
                or self.opinion_id is not None
            ):
                raise InvalidRemoteQuery("invalid operator seed query")
        elif self.kind == "treatment":
            oid = self.opinion_id
            if isinstance(oid, bool) or not isinstance(oid, int) or oid <= 0:
                raise InvalidRemoteQuery("opinion_id must be a positive integer")
            if self.term_ids or self.seed_text is not None or self.courts:
                raise InvalidRemoteQuery("treatment query carries extra text")
        else:
            raise InvalidRemoteQuery("unknown query kind")

    def render(self) -> str:
        """The CourtListener ``q`` string. Validated at the send boundary, every time."""
        self._validate()
        if self.kind == "terms":
            vocab = get_vocab()
            return " OR ".join(f'"{vocab[t].phrase}"' for t in self.term_ids)
        if self.kind == "seed":
            assert self.seed_text is not None
            return self.seed_text.strip()
        phrases = " OR ".join(f'"{p}"' for p in NEGATIVE_TREATMENT_PHRASES)
        return f"cites:({self.opinion_id}) AND ({phrases})"

    @property
    def q(self) -> str:
        return self.render()

    @classmethod
    def from_terms(
        cls,
        terms: Sequence[TermId],
        courts: Sequence[str] = (),
        date_range: tuple[date | None, date | None] | None = None,
    ) -> RemoteQuery:
        after, before = date_range or (None, None)
        return cls(
            "terms",
            term_ids=tuple(dict.fromkeys(terms)),
            courts=tuple(courts),
            filed_after=after,
            filed_before=before,
            _key=_KEY,
        )

    @classmethod
    def from_operator_seed(
        cls,
        capability: IngestCapability,
        query: str,
        courts: Sequence[str] = (),
        date_range: tuple[date | None, date | None] | None = None,
    ) -> RemoteQuery:
        after, before = date_range or (None, None)
        return cls(
            "seed",
            courts=tuple(courts),
            filed_after=after,
            filed_before=before,
            seed_text=query,
            _key=_KEY,
            _cap=capability,
        )

    @classmethod
    def negative_treatment(cls, opinion_id: int) -> RemoteQuery:
        return cls("treatment", opinion_id=opinion_id, _key=_KEY)
