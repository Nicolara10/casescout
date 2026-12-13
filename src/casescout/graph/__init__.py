"""Citation graph: edges built from stored opinions (+ optional paid inbound), queryable.

Imports ``store``, ``sources`` and ``domain`` only; ``eyecite`` loads lazily on first extraction.
``expand`` (leading authorities) and ``GoodLawChecker`` (caution signal) build on it.
"""

from casescout.graph.builder import (
    SOURCE_INBOUND,
    SOURCE_LOCAL,
    EdgeBuildReport,
    build_inbound_edges,
    build_local_edges,
)
from casescout.graph.expand import FilterPredicate, expand
from casescout.graph.extract import (
    CitationCover,
    citation_cover,
    extract_citation_groups,
    extract_citation_keys,
    extract_cited_clusters,
)
from casescout.graph.goodlaw import (
    FakeNegativeTreatmentSearch,
    GoodLawChecker,
    NegativeTreatmentSearch,
    NegTreatmentHit,
    court_can_overrule,
)
from casescout.graph.graph import CitationGraph

__all__ = [
    "SOURCE_INBOUND",
    "SOURCE_LOCAL",
    "CitationGraph",
    "EdgeBuildReport",
    "FakeNegativeTreatmentSearch",
    "FilterPredicate",
    "GoodLawChecker",
    "NegTreatmentHit",
    "NegativeTreatmentSearch",
    "build_inbound_edges",
    "build_local_edges",
    "court_can_overrule",
    "expand",
    "CitationCover",
    "citation_cover",
    "extract_citation_groups",
    "extract_citation_keys",
    "extract_cited_clusters",
]
