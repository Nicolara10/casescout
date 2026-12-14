"""Architecture test for the Step 12 modules (ARCHITECTURE §3).

* ``analysis.evidence`` is IMPURE: it may import ``store``, ``sources``, ``domain`` (and
  ``analysis``), nothing else (no ``llm``, ``config``, ``retrieval``, ``graph``, ``ingest``, ``agent``).
* ``analysis.verify`` is PURE: ``domain`` plus the pure ``analysis.quotes`` (whose ``verify_span`` it
  reuses) and itself; stdlib only otherwise (no pydantic import of its own, no I/O packages).
* ``analysis.textguard`` is PURE: stdlib and ``eyecite`` only (imported lazily, inside a function).
"""

from __future__ import annotations

import sys

import pytest

from test_architecture_store_ingest import SRC, _top_level_source
from test_domain_boundaries import BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL, _imported_modules

PACKAGE = ("casescout", "analysis")


def _read(name: str) -> str:
    return (SRC / f"casescout/analysis/{name}.py").read_text()


def _problems(
    source: str,
    *,
    casescout: tuple[str, ...],
    third_party: frozenset[str] = frozenset(),
    lazy: frozenset[str] = frozenset(),
) -> list[str]:
    """Imports in ``source`` that are not allowed.

    ``casescout`` lists allowed module prefixes (``casescout.domain`` also allows its submodules).
    Third-party modules must be in ``third_party``; those in ``lazy`` must not be top-level.
    """
    bad: list[str] = []
    top_level = _imported_modules(_top_level_source(source), PACKAGE)
    for module in sorted(_imported_modules(source, PACKAGE)):
        top = module.split(".")[0]
        if module in {BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL}:
            bad.append(module)
        elif top == "casescout":
            if module != "casescout" and not any(
                module == p or module.startswith(p + ".") for p in casescout
            ):
                bad.append(module)
        elif top in sys.stdlib_module_names:
            continue
        elif top in third_party:
            if top in lazy and module in top_level:
                bad.append(f"{module} (must be imported lazily, inside a function)")
        else:
            bad.append(module)
    return bad


def test_evidence_imports_store_sources_domain_only():
    allowed = (
        "casescout.store",
        "casescout.sources",
        "casescout.domain",
        "casescout.analysis.verify",  # the draft/evidence types only
        "casescout.analysis.excerpt",  # pure: nested-citation keys for the local lookup
    )
    assert _problems(_read("evidence"), casescout=allowed) == []
    mods = _imported_modules(_read("evidence"), PACKAGE)
    for forbidden in ("llm", "config", "retrieval", "graph", "ingest", "agent", "api", "evals"):
        assert not any(m.startswith(f"casescout.{forbidden}") for m in mods), forbidden


def test_verify_is_pure_domain_and_quotes_only():
    allowed = (
        "casescout.domain",
        "casescout.analysis.quotes",
        "casescout.analysis.verify",
        "casescout.analysis.excerpt",  # pure: context, framing and nested authorities
    )
    assert _problems(_read("verify"), casescout=allowed) == []
    mods = _imported_modules(_read("verify"), PACKAGE)
    for forbidden in (
        "store",
        "sources",
        "llm",
        "config",
        "retrieval",
        "graph",
        "ingest",
        "agent",
        "evidence",
    ):
        assert not any(m.startswith(f"casescout.{forbidden}") for m in mods), forbidden
    assert not any(m.startswith("casescout.analysis.evidence") for m in mods)
    # no I/O of its own either
    assert not {"httpx", "sqlite3", "socket", "requests"} & {m.split(".")[0] for m in mods}


def test_textguard_imports_eyecite_lazily_and_nothing_else():
    source = _read("textguard")
    allowed = frozenset({"eyecite"})
    assert (
        _problems(source, casescout=("casescout.domain",), third_party=allowed, lazy=allowed) == []
    )
    assert "eyecite" in _imported_modules(source, PACKAGE)  # really used...
    assert "eyecite" not in _imported_modules(_top_level_source(source), PACKAGE)  # ...but lazily


def test_importing_the_pure_modules_does_not_load_eyecite_or_the_store():
    import subprocess

    code = (
        "import sys\n"
        "import casescout.analysis.textguard, casescout.analysis.verify\n"
        "bad = [m for m in ('eyecite', 'sqlite3', 'httpx', 'casescout.store', 'casescout.sources')"
        " if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("source", "kwargs"),
    [
        ("from casescout.store import MetadataStore", {"casescout": ("casescout.domain",)}),
        ("from casescout.llm import LLMProvider", {"casescout": ("casescout.domain",)}),
        ("from casescout.config import Settings", {"casescout": ("casescout.domain",)}),
        ("import httpx", {"casescout": ("casescout.domain",)}),
        (
            "import eyecite",
            {
                "casescout": (),
                "third_party": frozenset({"eyecite"}),
                "lazy": frozenset({"eyecite"}),
            },
        ),
        (
            "from casescout.analysis.evidence import gather",
            {"casescout": ("casescout.domain", "casescout.analysis.verify")},
        ),
    ],
)
def test_scanner_rejects_forbidden_imports(source, kwargs):
    assert _problems(source, **kwargs)
