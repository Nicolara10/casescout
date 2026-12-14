"""Corpus ingestion: seed -> fetch -> map -> html to text -> attribute -> chunk -> embed -> store.

Imports ``sources``, ``store`` and ``domain`` only (ARCHITECTURE §3). ``__main__`` is the one
module here that also reads ``config``; it is deliberately not imported by this package.
"""

from casescout.ingest.attribution import (
    Writing,
    attributable_spans,
    attribute_writings,
)
from casescout.ingest.chunking import chunk_opinion
from casescout.ingest.mapping import case_from_cluster, case_from_hit, parse_precedential
from casescout.ingest.pipeline import IngestReport, run_ingest
from casescout.ingest.reattribute import ReattributeReport, run_reattribute
from casescout.ingest.seeds import QueryPlan, Seed, SeedError, load_seeds, plan_queries
from casescout.ingest.text import html_to_text, normalize_text

__all__ = [
    "IngestReport",
    "QueryPlan",
    "ReattributeReport",
    "Seed",
    "SeedError",
    "Writing",
    "attributable_spans",
    "attribute_writings",
    "case_from_cluster",
    "case_from_hit",
    "chunk_opinion",
    "html_to_text",
    "load_seeds",
    "normalize_text",
    "parse_precedential",
    "plan_queries",
    "run_ingest",
    "run_reattribute",
]
