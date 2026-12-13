"""Baseline and ``/compare`` (ARCHITECTURE §3, §14). A composition root: it may import the pipeline
packages and ``config``; nothing imports it except the composition root. Step 16 delivers
``BaselineRAG``, the failure-category classifier and ``CompareEngine``; the eval harness
(``run_eval``, suites, metrics) is Step 17.

Importing this package loads no ML library (the embedder and vector store are injected).
"""

from casescout.evals.baseline import (
    BASELINE_SYSTEM_PROMPT,
    BaselineItem,
    BaselineOutput,
    BaselineRAG,
    BaselineRun,
)
from casescout.evals.compare import CompareEngine, filters_for
from casescout.evals.failures import CompareLeak, build_report, classify_item, guard_report

__all__ = [
    "BASELINE_SYSTEM_PROMPT",
    "BaselineItem",
    "BaselineOutput",
    "BaselineRAG",
    "BaselineRun",
    "CompareEngine",
    "CompareLeak",
    "build_report",
    "classify_item",
    "filters_for",
    "guard_report",
]
