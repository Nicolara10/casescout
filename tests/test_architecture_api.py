"""Architecture test for ``api`` (ARCHITECTURE §3): a composition root.

* May import every pipeline package plus ``config`` and ``composition``; NOT ``ingest`` or ``evals``.
* Third-party: stdlib, pydantic, fastapi, starlette (``anyio`` comes in through fastapi).
* Importing the package loads no ML library (the embedder is built at app startup, not import).
* The H7 gate setting is not read here (``test_architecture_agent`` already pins it to composition).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import casescout.api
from test_architecture_store_ingest import _package, _rel, _top_level_source
from test_domain_boundaries import BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL, _imported_modules

API_FILES = sorted(Path(casescout.api.__file__).parent.rglob("*.py"))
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
    "composition",
    "api",
}
THIRD_PARTY = {"pydantic", "fastapi", "starlette"}
ML_LIBS = {"chromadb", "sentence_transformers", "torch", "numpy", "scipy", "transformers"}


def test_api_files_are_discovered():
    assert {"app.py", "errors.py", "logs.py", "middleware.py", "models.py"} <= {
        p.name for p in API_FILES
    }


@pytest.mark.parametrize("path", API_FILES, ids=_rel)
def test_api_imports_only_allowed_packages(path):
    bad = []
    for module in sorted(_imported_modules(path.read_text(), _package(path))):
        top = module.split(".")[0]
        if module in {BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL}:
            bad.append(module)
        elif top == "casescout":
            parts = module.split(".")
            if module != "casescout" and parts[1] not in ALLOWED_CASESCOUT:
                bad.append(module)
        elif top not in sys.stdlib_module_names and top not in THIRD_PARTY:
            bad.append(module)
    assert bad == []


@pytest.mark.parametrize("path", API_FILES, ids=_rel)
def test_api_has_no_heavy_ml_import_at_top_level(path):
    top = {
        m.split(".")[0]
        for m in _imported_modules(_top_level_source(path.read_text()), _package(path))
    }
    assert not top & ML_LIBS


def test_importing_the_api_package_loads_no_ml_library():
    code = (
        "import sys, casescout.api;"
        f"bad = sorted(m for m in {sorted(ML_LIBS)!r} if m in sys.modules);"
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
