"""Baseline, ``/compare`` and the eval harness (ARCHITECTURE §3, §14). A composition root: it may
import the pipeline packages and ``config``; nothing imports it except the composition root.

Step 16: ``BaselineRAG``, the failure classifier and ``CompareEngine``. Step 17: ``run_eval``,
suites (``suites/*.toml``), metrics, the report writer and ``python -m casescout.evals``.

Importing this package loads no ML library (the embedder and vector store are injected) and builds
no world: ``evals.world`` (which imports ``composition``) is imported lazily by the harness entry
points that need it, never by this ``__init__``.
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
    "run_eval",
]


def __getattr__(name: str):  # type: ignore[no-untyped-def]
    # ``run_eval`` pulls in the harness and ``evals.world`` (-> ``composition``); load it on demand
    # so ``composition`` can import this package's baseline without a cycle.
    if name == "run_eval":
        from casescout.evals.harness import run_eval

        return run_eval
    raise AttributeError(name)
