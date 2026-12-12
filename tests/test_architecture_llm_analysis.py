"""Architecture test for ``llm`` and ``analysis.{issues,prompts,quotes,stance}`` (ARCHITECTURE §3).

* ``llm`` imports only ``casescout.llm``/``casescout.domain``, stdlib, pydantic, and ``anthropic``
  (lazily, inside a function; never at module top level).
* ``analysis`` modules built so far (``issues``, ``prompts``, ``quotes``, ``stance``) import only ``casescout.llm``,
  ``casescout.domain``, ``casescout.analysis``, stdlib, and pydantic. Neither package imports
  ``config`` (the composition root passes values in) or any I/O package.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import casescout.analysis
import casescout.llm
from test_architecture_store_ingest import SRC, _package, _rel, _top_level_source
from test_domain_boundaries import BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL, _imported_modules

LLM_FILES = sorted(Path(casescout.llm.__file__).parent.rglob("*.py"))
ANALYSIS_FILES = sorted(Path(casescout.analysis.__file__).parent.rglob("*.py"))
PYDANTIC = frozenset({"pydantic", "pydantic_core", "typing_extensions"})


def _violations(
    source: str, package: tuple[str, ...], allowed: set[str], lazy: frozenset[str] = frozenset()
) -> list[str]:
    bad: list[str] = []
    top_level = _imported_modules(_top_level_source(source), package)
    for module in sorted(_imported_modules(source, package)):
        top = module.split(".")[0]
        if module in {BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL}:
            bad.append(module)
        elif top == "casescout":
            parts = module.split(".")
            if module != "casescout" and (len(parts) < 2 or parts[1] not in allowed):
                bad.append(module)
        elif top in lazy:
            if module in top_level:
                bad.append(f"{module} (must be imported lazily, inside a function)")
        elif top not in sys.stdlib_module_names and top not in PYDANTIC:
            bad.append(module)
    return bad


def test_files_are_discovered():
    assert {"base.py", "anthropic_provider.py", "fake.py"} <= {p.name for p in LLM_FILES}
    assert {"issues.py", "prompts.py", "quotes.py", "stance.py"} <= {p.name for p in ANALYSIS_FILES}


@pytest.mark.parametrize("path", LLM_FILES, ids=_rel)
def test_llm_imports_domain_only_and_anthropic_lazily(path):
    bad = _violations(
        path.read_text(), _package(path), {"domain", "llm"}, lazy=frozenset({"anthropic"})
    )
    assert bad == []


@pytest.mark.parametrize(
    "path",
    [p for p in ANALYSIS_FILES if p.name in {"issues.py", "prompts.py", "quotes.py", "stance.py"}],
    ids=_rel,
)
def test_analysis_issues_imports_llm_and_domain_only(path):
    assert _violations(path.read_text(), _package(path), {"domain", "llm", "analysis"}) == []


def test_quotes_is_pure_and_stance_has_no_store_sources_ingest():
    quotes = _imported_modules(
        (SRC / "casescout/analysis/quotes.py").read_text(), ("casescout", "analysis")
    )
    assert not any(m.startswith("casescout.llm") for m in quotes)  # verifier is pure: domain only
    for name in ("quotes", "stance"):
        mods = _imported_modules(
            (SRC / f"casescout/analysis/{name}.py").read_text(), ("casescout", "analysis")
        )
        for forbidden in ("store", "sources", "ingest", "config", "retrieval", "graph", "agent"):
            assert not any(m.startswith(f"casescout.{forbidden}") for m in mods), (name, forbidden)


def test_shared_normalization_lives_in_domain_and_is_import_clean():
    path = SRC / "casescout/domain/normalize.py"
    assert path.exists()
    mods = _imported_modules(path.read_text(), ("casescout", "domain"))
    assert not any(
        m.startswith("casescout.") and not m.startswith("casescout.domain") for m in mods
    )


def test_no_config_import_in_llm_or_analysis():
    for path in [*LLM_FILES, *ANALYSIS_FILES]:
        assert "casescout.config" not in _imported_modules(path.read_text(), _package(path))


def test_anthropic_import_is_real_but_not_top_level():
    src = (SRC / "casescout/llm/anthropic_provider.py").read_text()
    pkg = ("casescout", "llm")
    assert "anthropic" in _imported_modules(src, pkg)
    assert "anthropic" not in _imported_modules(_top_level_source(src), pkg)


@pytest.mark.parametrize(
    "source",
    [
        "from casescout.config import Settings",
        "from casescout.store import x",
        "import httpx",
        "import anthropic",  # top level
    ],
)
def test_scanner_rejects_forbidden_imports(source):
    assert _violations(source, ("casescout", "llm"), {"domain", "llm"}, frozenset({"anthropic"}))


PURE_RANKING = {"binding.py", "authority.py", "rerank.py"}


def test_ranking_modules_import_domain_and_each_other_only():
    """``analysis.{binding,authority,rerank}`` are pure: domain (+ each other) and stdlib only.

    No ``llm``, ``store``, ``sources``, ``config``, ``graph``, ``retrieval`` or ``agent``; in
    particular ``authority`` does not import ``graph.goodlaw`` (the Step 8 court-authority rules
    stay where they are)."""
    found = {p.name for p in ANALYSIS_FILES} & PURE_RANKING
    assert found == PURE_RANKING
    allowed_analysis = ("casescout.analysis.binding", "casescout.analysis.authority")
    for path in ANALYSIS_FILES:
        if path.name not in PURE_RANKING:
            continue
        assert _violations(path.read_text(), _package(path), {"domain", "analysis"}) == []
        mods = _imported_modules(path.read_text(), _package(path))
        for module in mods:
            if module.startswith("casescout.analysis"):
                # ``from casescout.analysis.binding import assess`` is reported as ``...binding.assess``
                assert module.startswith(allowed_analysis), (path.name, module)
        assert not any(m.startswith("casescout.llm") for m in mods), path.name
        assert not any(m.startswith("pydantic") for m in mods), path.name  # stdlib + domain only
