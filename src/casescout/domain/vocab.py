"""Curated legal-issue vocabulary loader (Step 2 starter; Step 4 extends ``VOCAB``)."""

from __future__ import annotations

import re
import tomllib
from functools import lru_cache
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict

TermId = str

# Public so schema fields (``domain.issues``) validate TermIds with the same rule as the loader.
TERM_ID_PATTERN: Final = r"[a-z][a-z0-9_]{0,63}"
_TERM_ID = re.compile(TERM_ID_PATTERN)
# Quoted-phrase safe: no quotes, parentheses, colons, or query operators.
_PHRASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .,'/&-]{0,79}")


class VocabTerm(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: TermId
    phrase: str
    description: str = ""


def load_vocab(path: Path | str | None = None) -> dict[TermId, VocabTerm]:
    """Load and validate a vocabulary TOML file (default: the packaged ``vocab.toml``)."""
    if path is None:
        raw = resources.files("casescout.domain").joinpath("vocab.toml").read_bytes()
    else:
        raw = Path(path).read_bytes()
    terms = tomllib.loads(raw.decode("utf-8")).get("terms", {})
    vocab: dict[TermId, VocabTerm] = {}
    for term_id, body in terms.items():
        if not _TERM_ID.fullmatch(term_id):
            raise ValueError(f"invalid vocab term id: {term_id!r}")
        term = VocabTerm(id=term_id, phrase=body["phrase"], description=body.get("description", ""))
        if not _PHRASE.fullmatch(term.phrase):
            raise ValueError(f"invalid vocab phrase for {term_id!r}")
        vocab[term_id] = term
    return vocab


@lru_cache
def get_vocab() -> MappingProxyType[TermId, VocabTerm]:
    """The packaged vocabulary, loaded once into an immutable mapping.

    ``RemoteQuery`` renders only from this mapping; callers cannot substitute their own.
    """
    return MappingProxyType(load_vocab())
