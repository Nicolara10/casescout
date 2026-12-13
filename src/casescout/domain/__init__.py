"""Pure domain types. Imports only stdlib, pydantic, and other ``casescout.domain`` modules."""

from casescout.domain.base import TemplateText
from casescout.domain.cases import Case, Chunk, Citation, Opinion, cluster_url
from casescout.domain.citations import REPORTERS, CitationKey
from casescout.domain.courts import CourtEntry, CourtInfo, get_courts
from casescout.domain.enums import (
    BasisCode,
    BindingStatus,
    CitationStatus,
    ConditionCode,
    CourtLevel,
    CourtSystem,
    GoodLawStatus,
    LawType,
    NoticeCode,
    PrecedentialStatus,
    ScoreComponent,
    Stance,
    UserSide,
)
from casescout.domain.issues import Forum, Issue, IssueSummary
from casescout.domain.results import (
    DISCLAIMER,
    GOOD_LAW_CAUTION,
    REQUEST_ID_PATTERN,
    BindingAssessment,
    GoodLawSignal,
    RankedCase,
    ResearchResponse,
    StanceResult,
    UsageSummary,
    VerificationSummary,
)
from casescout.domain.spans import SourceSpan, Span
from casescout.domain.statutes import CitedStatuteRef, FederalStatute, Statute, revalidate_statute
from casescout.domain.templates import NOTICE_TEMPLATES, is_template_text
from casescout.domain.vocab import TermId, VocabTerm, get_vocab, load_vocab

__all__ = [
    "DISCLAIMER",
    "GOOD_LAW_CAUTION",
    "NOTICE_TEMPLATES",
    "REPORTERS",
    "REQUEST_ID_PATTERN",
    "BasisCode",
    "BindingAssessment",
    "BindingStatus",
    "Case",
    "Chunk",
    "Citation",
    "CitationKey",
    "CitationStatus",
    "CitedStatuteRef",
    "ConditionCode",
    "CourtEntry",
    "CourtInfo",
    "CourtLevel",
    "CourtSystem",
    "FederalStatute",
    "Forum",
    "GoodLawSignal",
    "GoodLawStatus",
    "Issue",
    "IssueSummary",
    "LawType",
    "NoticeCode",
    "Opinion",
    "PrecedentialStatus",
    "RankedCase",
    "ResearchResponse",
    "ScoreComponent",
    "SourceSpan",
    "Span",
    "Stance",
    "StanceResult",
    "Statute",
    "TemplateText",
    "TermId",
    "UsageSummary",
    "UserSide",
    "VerificationSummary",
    "VocabTerm",
    "cluster_url",
    "is_template_text",
    "get_courts",
    "get_vocab",
    "load_vocab",
    "revalidate_statute",
]
