"""Architecture test for ``agent`` (ARCHITECTURE §3, §6.2).

* ``agent`` may import ``retrieval``, ``graph``, ``analysis``, ``llm``, ``store``, ``sources``,
  ``domain`` (and itself). NOT ``config``, ``ingest``, ``api``, ``evals`` or the composition root.
  Third-party: stdlib and pydantic only.
* The H7 gate setting is read in exactly one place: the composition root.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import casescout.agent
from test_architecture_llm_analysis import _violations
from test_architecture_store_ingest import SRC, _package, _rel, _top_level_source
from test_domain_boundaries import _imported_modules

AGENT_FILES = sorted(Path(casescout.agent.__file__).parent.rglob("*.py"))
ALLOWED = {"retrieval", "graph", "analysis", "llm", "store", "sources", "domain", "agent"}


def test_agent_files_are_discovered():
    names = {p.name for p in AGENT_FILES}
    assert {
        "agent.py",
        "budget.py",
        "state.py",
        "assemble.py",
        "classify.py",
        "selfcheck.py",
    } <= names


@pytest.mark.parametrize("path", AGENT_FILES, ids=_rel)
def test_agent_imports_only_allowed_packages(path):
    assert _violations(path.read_text(), _package(path), ALLOWED) == []


@pytest.mark.parametrize("path", AGENT_FILES, ids=_rel)
def test_agent_never_imports_config_or_the_composition_root(path):
    mods = _imported_modules(path.read_text(), _package(path))
    for forbidden in ("casescout.config", "casescout.composition", "casescout.ingest"):
        assert not any(m == forbidden or m.startswith(forbidden + ".") for m in mods), forbidden


def test_assemble_is_pure_and_never_sees_stance_results_or_llm():
    mods = _imported_modules(
        (SRC / "casescout/agent/assemble.py").read_text(), ("casescout", "agent")
    )
    assert not any(
        m.startswith(("casescout.llm", "casescout.store", "casescout.sources")) for m in mods
    )
    source = (SRC / "casescout/agent/assemble.py").read_text()
    for needle in ("StanceResult", "rationale", "local_queries", "statute_hints"):
        assert needle not in source.replace('"""', "").split("def assemble")[1], needle


def test_remote_gate_setting_is_read_only_in_the_composition_root():
    """Attribute reads (``settings.remote_search_enabled``), not docstring mentions."""
    readers = []
    for path in sorted((SRC / "casescout").rglob("*.py")):
        tree = ast.parse(path.read_text())
        if any(
            isinstance(n, ast.Attribute) and n.attr == "remote_search_enabled"
            for n in ast.walk(tree)
        ):
            readers.append(str(path.relative_to(SRC)))
    # ``config.py`` DEFINES the setting and cross-validates it (``check_local_only``, which refuses
    # the contradictory local-only combination); nothing else may read it.
    assert readers == ["casescout/composition.py", "casescout/config.py"]


def test_local_only_setting_is_read_only_in_config_and_the_composition_root():
    """Same discipline as the remote gate: the query-time source switch has ONE reader."""
    readers = []
    for path in sorted((SRC / "casescout").rglob("*.py")):
        tree = ast.parse(path.read_text())
        if any(
            isinstance(n, ast.Attribute) and n.attr == "local_only_sources" for n in ast.walk(tree)
        ):
            readers.append(str(path.relative_to(SRC)))
    assert readers == ["casescout/composition.py", "casescout/config.py"]


def test_no_heavy_ml_imports_at_top_level_in_agent():
    heavy = {"chromadb", "sentence_transformers", "torch", "numpy", "scipy", "transformers"}
    for path in AGENT_FILES:
        top = {
            m.split(".")[0]
            for m in _imported_modules(_top_level_source(path.read_text()), _package(path))
        }
        assert not top & heavy, path.name
