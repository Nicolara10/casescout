"""Architecture test for ``evals`` (ARCHITECTURE §3): a composition root.

* May import the pipeline packages plus ``config``; nothing else of ours (not ``api``, ``ingest``,
  ``composition``).
* Only the composition root imports ``evals``.
* Third-party: stdlib and pydantic. No heavy ML library at import time.
* ``world.py`` (the eval harness's one wiring module) alone may also import ``composition`` (to
  build the agent exactly as the product does), ``ingest`` (to seed the corpus through the REAL
  per-writing attribution function, Step 18c) and ``httpx`` (the recording transport that keeps
  every source request offline). ``evals/__init__`` never imports it eagerly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import casescout.evals
from test_architecture_store_ingest import _package, _rel, _top_level_source
from test_domain_boundaries import BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL, _imported_modules

SRC = Path(casescout.evals.__file__).parent.parent
EVALS_FILES = sorted(Path(casescout.evals.__file__).parent.rglob("*.py"))
ALLOWED_CASESCOUT = {
    "agent",
    "analysis",
    "retrieval",
    "graph",
    "store",
    "sources",
    "llm",
    "domain",
    "config",
    "evals",
}
THIRD_PARTY = {"pydantic"}
WORLD_EXTRA_CASESCOUT = {"composition", "ingest"}
WORLD_EXTRA_THIRD_PARTY = {"httpx"}
ML_LIBS = {"chromadb", "sentence_transformers", "torch", "numpy", "scipy", "transformers"}


def test_evals_files_are_discovered():
    assert {
        "baseline.py",
        "failures.py",
        "compare.py",
        "suite.py",
        "metrics.py",
        "harness.py",
        "report.py",
        "world.py",
        "attribution.py",
        "index_check.py",
        "__main__.py",
    } <= {p.name for p in EVALS_FILES}


@pytest.mark.parametrize("path", EVALS_FILES, ids=_rel)
def test_evals_imports_only_allowed_packages(path):
    bad = []
    is_world = path.name == "world.py"
    allowed = ALLOWED_CASESCOUT | (WORLD_EXTRA_CASESCOUT if is_world else set())
    if path.name == "attribution.py":  # the H2 gate drives the real ingest attribution function
        allowed = allowed | {"ingest"}
    third = THIRD_PARTY | (WORLD_EXTRA_THIRD_PARTY if is_world else set())
    for module in sorted(_imported_modules(path.read_text(), _package(path))):
        top = module.split(".")[0]
        if module in {BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL}:
            bad.append(module)
        elif top == "casescout":
            parts = module.split(".")
            if module != "casescout" and parts[1] not in allowed:
                bad.append(module)
        elif top not in sys.stdlib_module_names and top not in third:
            bad.append(module)
    assert bad == []


@pytest.mark.parametrize("path", EVALS_FILES, ids=_rel)
def test_evals_has_no_heavy_ml_import_at_top_level(path):
    top = {
        m.split(".")[0]
        for m in _imported_modules(_top_level_source(path.read_text()), _package(path))
    }
    assert not top & ML_LIBS


def test_importing_evals_loads_no_ml_library():
    code = (
        "import sys, casescout.evals;"
        f"bad = sorted(m for m in {sorted(ML_LIBS)!r} if m in sys.modules);"
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_only_the_composition_root_imports_evals():
    importers = []
    for path in sorted(SRC.rglob("*.py")):
        if "evals" in path.relative_to(SRC).parts:
            continue
        for module in _imported_modules(path.read_text(), _package(path)):
            if module == "casescout.evals" or module.startswith("casescout.evals."):
                importers.append(str(path.relative_to(SRC)))
    assert sorted(set(importers)) == ["composition.py"]


def test_importing_the_api_with_compare_off_does_not_import_evals():
    code = (
        "import sys, casescout.api, casescout.composition;"
        "print('casescout.evals' in sys.modules); sys.exit(1 if 'casescout.evals' in sys.modules else 0)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_building_the_compare_engine_uses_the_shared_limits_helper(tmp_path):
    import types

    from casescout.composition import build_compare_engine
    from casescout.config import Settings
    from casescout.evals.baseline import default_limits

    settings = Settings(_env_file=None, data_dir=tmp_path, baseline_max_tokens=700)
    runtime = types.SimpleNamespace(
        agent=object(), store=object(), vectors=object(), embedder=object(), provider=object()
    )
    engine = build_compare_engine(settings, runtime)  # type: ignore[arg-type]
    assert engine._baseline._limits == default_limits(
        700,
        llm_input_tokens=settings.request_llm_input_tokens_budget,
        wall_clock_seconds=settings.request_wall_clock_seconds,
    )


def test_importing_evals_does_not_load_the_world_or_composition():
    code = (
        "import sys, casescout.evals;"
        "bad = [m for m in ('casescout.evals.world', 'casescout.composition')"
        " if m in sys.modules];"
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_the_harness_entry_point_loads_no_ml_library():
    code = (
        "import sys, casescout.evals.harness, casescout.evals.report;"
        f"bad = sorted(m for m in {sorted(ML_LIBS)!r} if m in sys.modules);"
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
