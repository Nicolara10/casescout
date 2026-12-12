"""Citation graph: edges built from stored opinions (+ optional paid inbound), queryable.

Imports ``store``, ``sources`` and ``domain`` only; ``eyecite`` loads lazily on first extraction.
Expansion and good-law (Step 8) build on ``CitationGraph``.
"""

from casescout.graph.builder import (
    SOURCE_INBOUND,
    SOURCE_LOCAL,
    EdgeBuildReport,
    build_inbound_edges,
    build_local_edges,
)
from casescout.graph.extract import extract_citation_keys, extract_cited_clusters
from casescout.graph.graph import CitationGraph

__all__ = [
    "SOURCE_INBOUND",
    "SOURCE_LOCAL",
    "CitationGraph",
    "EdgeBuildReport",
    "build_inbound_edges",
    "build_local_edges",
    "extract_citation_keys",
    "extract_cited_clusters",
]
