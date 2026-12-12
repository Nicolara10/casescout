"""Architecture test for ``store`` and ``ingest`` (ARCHITECTURE §3 allowed-imports table).

* ``store`` may import only ``casescout.domain`` (and itself). Its only third-party imports are the
  lazy ML libraries, and only inside functions, never at module top level.
* ``ingest`` may import ``casescout.sources``, ``casescout.store``, ``casescout.domain`` (and
  itself); stdlib only otherwise. Only ``ingest/__main__.py`` may also import ``casescout.config``.
* Nothing in either package imports an ML library when the module is imported (CI installs only
  ``.[dev]``).

TODO(later step): fold into the full allowed-imports matrix test for every package.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

import casescout.graph
import casescout.ingest
import casescout.retrieval
import casescout.store
from test_domain_boundaries import BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL, _imported_modules

ML_LIBS = frozenset(
    {"chromadb", "sentence_transformers", "torch", "numpy", "scipy", "transformers"}
)
SRC = Path(casescout.store.__file__).parent.parent.parent
STORE_FILES = sorted(Path(casescout.store.__file__).parent.rglob("*.py"))
INGEST_FILES = sorted(Path(casescout.ingest.__file__).parent.rglob("*.py"))
RETRIEVAL_FILES = sorted(Path(casescout.retrieval.__file__).parent.rglob("*.py"))
GRAPH_FILES = sorted(Path(casescout.graph.__file__).parent.rglob("*.py"))
# Third-party libraries ``graph`` may import (both are normal runtime dependencies).
GRAPH_THIRD_PARTY = frozenset({"eyecite", "networkx"})


def _package(path: Path) -> tuple[str, ...]:
    return path.relative_to(SRC).with_suffix("").parts[:-1]


def _top_level_source(source: str) -> str:
    """Only the import statements that run when the module is imported (not inside functions)."""

    class _Collect(ast.NodeVisitor):
        def __init__(self) -> None:
            self.imports: list[ast.stmt] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return  # deferred until called

        visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

        def visit_Import(self, node: ast.Import) -> None:
            self.imports.append(node)

        visit_ImportFrom = visit_Import  # noqa: N815

    collector = _Collect()
    collector.visit(ast.parse(source))
    return ast.unparse(ast.Module(body=collector.imports, type_ignores=[]))


def _violations(
    path: Path, allowed_casescout: set[str], *, ml_in_functions: bool, source: str | None = None
) -> list[str]:
    source = path.read_text(encoding="utf-8") if source is None else source
    package = _package(path)
    bad: list[str] = []
    top_level = _imported_modules(_top_level_source(source), package)
    everywhere = _imported_modules(source, package)
    for module in sorted(everywhere):
        top = module.split(".")[0]
        if module in {BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL}:
            bad.append(module)
        elif top == "casescout":
            parts = module.split(".")
            if module != "casescout" and (len(parts) < 2 or parts[1] not in allowed_casescout):
                bad.append(module)
        elif top in ML_LIBS:
            if not ml_in_functions or module in top_level:
                bad.append(f"{module} (ML libraries must be imported lazily, inside functions)")
        elif top not in sys.stdlib_module_names:
            bad.append(module)
    return bad


def _rel(path: Path) -> str:
    return str(path.relative_to(SRC / "casescout"))


def test_files_are_discovered():
    names = {p.name for p in STORE_FILES}
    assert {"metadata.py", "embedder.py", "vectors.py", "schema.py"} <= names
    assert {"pipeline.py", "attribution.py", "chunking.py", "__main__.py", "text.py"} <= {
        p.name for p in INGEST_FILES
    }
    assert {"filters.py", "fusion.py", "models.py", "remote.py", "retriever.py"} <= {
        p.name for p in RETRIEVAL_FILES
    }


@pytest.mark.parametrize("path", STORE_FILES, ids=_rel)
def test_store_imports_only_domain_and_lazy_ml(path):
    assert _violations(path, {"domain", "store"}, ml_in_functions=True) == []


@pytest.mark.parametrize("path", [p for p in INGEST_FILES if p.name != "__main__.py"], ids=_rel)
def test_ingest_imports_sources_store_domain_only(path):
    assert _violations(path, {"sources", "store", "domain", "ingest"}, ml_in_functions=False) == []


@pytest.mark.parametrize("path", RETRIEVAL_FILES, ids=_rel)
def test_retrieval_imports_store_sources_domain_only(path):
    allowed = {"store", "sources", "domain", "retrieval"}
    assert _violations(path, allowed, ml_in_functions=False) == []
    imported = _imported_modules(path.read_text(), _package(path))
    # config / llm / agent / api are forbidden, and from ``sources`` retrieval may only use the
    # typed error hierarchy (so it can never build a client or issue a request itself).
    assert not {
        m
        for m in imported
        if m.split(".")[:2]
        in (
            ["casescout", "config"],
            ["casescout", "llm"],
            ["casescout", "agent"],
            ["casescout", "api"],
        )
    }
    sources = {m for m in imported if m.startswith("casescout.sources")}
    assert all(m.startswith("casescout.sources.errors") for m in sources - {"casescout.sources"})


def _graph_violations(path: Path, allowed_casescout: set[str]) -> list[str]:
    bad = _violations(path, allowed_casescout, ml_in_functions=False)
    return [m for m in bad if m.split(".")[0] not in GRAPH_THIRD_PARTY]


@pytest.mark.parametrize("path", [p for p in GRAPH_FILES if p.name != "__main__.py"], ids=_rel)
def test_graph_imports_store_sources_domain_only(path):
    assert _graph_violations(path, {"store", "sources", "domain", "graph"}) == []
    imported = _imported_modules(path.read_text(), _package(path))
    assert "casescout.config" not in imported


def test_only_the_graph_composition_root_may_import_config():
    main = next(p for p in GRAPH_FILES if p.name == "__main__.py")
    assert _graph_violations(main, {"store", "sources", "domain", "graph", "config"}) == []
    assert "casescout.config" in _imported_modules(main.read_text(), _package(main))


@pytest.mark.parametrize(
    "source", ["from casescout.retrieval import x", "import httpx", "import chromadb"]
)
def test_graph_scanner_rejects_other_packages_and_unlisted_libraries(source):
    path = SRC / "casescout/graph/x.py"
    allowed = {"store", "sources", "domain", "graph"}
    assert _violations(path, allowed, ml_in_functions=False, source=source)
    assert _violations(path, allowed, ml_in_functions=False, source="import eyecite") != []
    # ...and eyecite / networkx are the two third-party libraries graph is explicitly granted.
    third = [m for m in _violations(path, allowed, ml_in_functions=False, source="import eyecite")]
    assert [m for m in third if m.split(".")[0] not in GRAPH_THIRD_PARTY] == []


def test_eyecite_is_imported_lazily_in_graph():
    extract = (SRC / "casescout/graph/extract.py").read_text()
    assert "eyecite" in _imported_modules(extract, ("casescout", "graph"))
    assert "eyecite" not in _imported_modules(_top_level_source(extract), ("casescout", "graph"))


def test_only_the_ingest_composition_root_may_import_config():
    main = next(p for p in INGEST_FILES if p.name == "__main__.py")
    allowed = {"sources", "store", "domain", "ingest", "config"}
    assert _violations(main, allowed, ml_in_functions=False) == []
    assert "casescout.config" in _imported_modules(main.read_text(), _package(main))
    others = [p for p in INGEST_FILES if p is not main]
    for path in others:
        assert "casescout.config" not in _imported_modules(path.read_text(), _package(path))


def test_ml_libraries_are_not_imported_at_module_top_level_anywhere():
    for path in [*STORE_FILES, *INGEST_FILES, *RETRIEVAL_FILES, *GRAPH_FILES]:
        top = _imported_modules(_top_level_source(path.read_text()), _package(path))
        assert not {m for m in top if m.split(".")[0] in ML_LIBS}, _rel(path)


def test_ml_imports_exist_only_where_expected():
    """The lazy imports are real (so the guard above is not vacuous)."""
    embedder = (SRC / "casescout/store/embedder.py").read_text()
    vectors = (SRC / "casescout/store/vectors.py").read_text()
    assert "sentence_transformers" in _imported_modules(embedder, ("casescout", "store"))
    assert "chromadb" in _imported_modules(vectors, ("casescout", "store"))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from casescout.retrieval import x", "casescout.retrieval"),
        ("from casescout.config import x", "casescout.config"),
        ("import httpx", "httpx"),
        ("import chromadb", "chromadb"),
        ("from sentence_transformers import SentenceTransformer", "sentence_transformers"),
        ("import importlib\nimportlib.import_module(name)", DYNAMIC_NON_LITERAL),
    ],
)
def test_scanner_flags_violations(source, expected):
    path = SRC / "casescout/store/x.py"
    found = _violations(path, {"domain", "store"}, ml_in_functions=False, source=source)
    assert any(expected in item for item in found)


def test_scanner_allows_lazy_ml_inside_functions_only_when_permitted():
    path = SRC / "casescout/store/x.py"
    lazy = "def f():\n    import chromadb\n"
    assert _violations(path, {"domain", "store"}, ml_in_functions=True, source=lazy) == []
    assert _violations(path, {"domain", "store"}, ml_in_functions=False, source=lazy)
    eager = "import chromadb\n"
    assert _violations(path, {"domain", "store"}, ml_in_functions=True, source=eager)
