"""Architecture test: ``casescout.domain`` is pure (ARCHITECTURE §3 dependency rule).

Every ``*.py`` under ``casescout/domain`` (recursively) may import only: the standard library,
pydantic (plus ``pydantic_core`` / ``typing_extensions``), and ``casescout.domain*``.

TODO(later step): fold this into ``tests/test_architecture.py`` with the full allowed-imports
matrix for every package (§3).
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import casescout.domain

DOMAIN_DIR = Path(casescout.domain.__file__).parent
SRC_DIR = DOMAIN_DIR.parent.parent
FORBIDDEN = (
    "sources",
    "store",
    "retrieval",
    "graph",
    "analysis",
    "agent",
    "api",
    "ingest",
    "llm",
    "evals",
    "config",
)
THIRD_PARTY_ALLOWED = frozenset({"pydantic", "pydantic_core", "typing_extensions"})
BEYOND_TOP_LEVEL = "<relative import beyond top-level package>"
DYNAMIC_NON_LITERAL = "<dynamic import with non-literal module name>"
DOMAIN_FILES = sorted(DOMAIN_DIR.rglob("*.py"))


def _is_domain(name: str) -> bool:
    return name == "casescout.domain" or name.startswith("casescout.domain.")


def _package_parts(path: Path) -> tuple[str, ...]:
    """Package that contains ``path`` (the base for its relative imports)."""
    rel = path.relative_to(SRC_DIR).with_suffix("").parts
    return rel[:-1]


def _imported_modules(source: str, package: tuple[str, ...]) -> set[str]:
    """Every absolute module name the source imports, resolving relative and dynamic imports."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):  # ast.walk also covers imports inside functions
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                up = node.level - 1
                if up >= len(package):  # Python itself rejects this: beyond the top-level package
                    found.add(BEYOND_TOP_LEVEL)
                    continue
                base = list(package[: len(package) - up])
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            found.add(target)
            # ``from pkg import name`` may import the submodule ``pkg.name``.
            found.update(f"{target}.{alias.name}" if target else alias.name for alias in node.names)
        elif isinstance(node, ast.Call) and _is_dynamic_import(node.func):
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("."):
                    found.add(BEYOND_TOP_LEVEL)  # relative dynamic import: never allowed
                else:
                    found.add(arg.value)
            else:
                found.add(DYNAMIC_NON_LITERAL)
    return found


def _is_dynamic_import(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id in {"__import__", "import_module"}
    return isinstance(func, ast.Attribute) and func.attr in {"import_module", "__import__"}


def _violations(modules: set[str]) -> list[str]:
    bad: list[str] = []
    for module in sorted(modules):
        top = module.split(".")[0]
        if module in {BEYOND_TOP_LEVEL, DYNAMIC_NON_LITERAL}:
            bad.append(module)
        elif top == "casescout":
            # The bare root package is harmless; any submodule must be casescout.domain*.
            if module != "casescout" and not _is_domain(module):
                bad.append(module)
        elif top not in sys.stdlib_module_names and top not in THIRD_PARTY_ALLOWED:
            bad.append(module)
    return bad


def _check(source: str, package: tuple[str, ...] = ("casescout", "domain")) -> list[str]:
    return _violations(_imported_modules(source, package))


def _rel(path: Path) -> str:
    return str(path.relative_to(DOMAIN_DIR))


# --- the real check ----------------------------------------------------------------------------


def test_domain_files_are_discovered_recursively():
    names = {_rel(p) for p in DOMAIN_FILES}
    assert {"__init__.py", "base.py", "cases.py", "enums.py", "issues.py"} <= names
    assert {"results.py", "spans.py", "statutes.py"} <= names


@pytest.mark.parametrize("path", DOMAIN_FILES, ids=_rel)
def test_domain_file_imports_only_stdlib_pydantic_and_domain(path):
    imports = _imported_modules(path.read_text(encoding="utf-8"), _package_parts(path))
    assert _violations(imports) == [], f"{_rel(path)} has forbidden imports"


@pytest.mark.parametrize("path", DOMAIN_FILES, ids=_rel)
def test_domain_file_does_not_import_named_packages(path):
    for module in _imported_modules(path.read_text(encoding="utf-8"), _package_parts(path)):
        for forbidden in FORBIDDEN:
            target = f"casescout.{forbidden}"
            assert module != target and not module.startswith(
                target + "."
            ), f"{_rel(path)} imports {module}"


def test_all_domain_modules_import_cleanly():
    names = ["casescout.domain"] + [
        m.name for m in pkgutil.walk_packages(casescout.domain.__path__, "casescout.domain.")
    ]
    assert len(names) > 8
    for name in names:
        importlib.import_module(name)


def test_domain_imports_with_no_env_and_no_network():
    """Fresh interpreter, empty environment, sockets disabled; every domain module is imported and
    no other casescout package is pulled in transitively."""
    code = (
        "import importlib, pkgutil, socket, sys\n"
        "def _deny(*a, **k): raise RuntimeError('network disabled')\n"
        "socket.socket.connect = _deny\n"
        "socket.create_connection = _deny\n"
        "socket.getaddrinfo = _deny\n"
        "import casescout.domain as d\n"
        "names = [m.name for m in pkgutil.walk_packages(d.__path__, 'casescout.domain.')]\n"
        "assert names, names\n"
        "for n in names: importlib.import_module(n)\n"
        "bad = [m for m in sys.modules if m.startswith('casescout.')"
        " and not m.startswith('casescout.domain')]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env={
            "PATH": ""
        },  # no API keys or settings; the editable install is found via site-packages
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# --- scanner self-tests: each of these MUST be flagged -----------------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from ..config import x", "casescout.config"),
        ("from .. import config", "casescout.config"),
        ("from .. import sources", "casescout.sources"),
        ("from ..sources.models import X", "casescout.sources.models"),
        ("from ... import anything", BEYOND_TOP_LEVEL),
        ("from ....x import y", BEYOND_TOP_LEVEL),
        ("def f():\n    from casescout.sources import models\n", "casescout.sources"),
        ("def f():\n    import casescout.store\n", "casescout.store"),
        ("from casescout import config", "casescout.config"),
        ("from casescout.llm import LLMProvider", "casescout.llm"),
        ("import casescout.analysis.quotes", "casescout.analysis.quotes"),
        ("import importlib\nimportlib.import_module('casescout.config')", "casescout.config"),
        (
            "from importlib import import_module\nimport_module('casescout.store')",
            "casescout.store",
        ),
        ("__import__('casescout.sources')", "casescout.sources"),
        ("import importlib\nimportlib.import_module('..config')", BEYOND_TOP_LEVEL),
        ("import importlib\nimportlib.import_module(name)", DYNAMIC_NON_LITERAL),
        ("import httpx", "httpx"),
        ("from eyecite import get_citations", "eyecite"),
        ("import anthropic.types", "anthropic.types"),
        ("from casescout.domain_x import y", "casescout.domain_x"),
    ],
)
def test_scanner_flags_violation(source, expected):
    assert expected in _check(source)


def test_scanner_resolves_relative_imports_from_a_subpackage():
    sub = ("casescout", "domain", "sub")
    assert _check("from . import sibling\nfrom .sibling import x\nfrom .. import cases", sub) == []
    assert "casescout.config" in _check("from ...config import x", sub)  # leaves the domain
    assert "casescout.sources" in _check("from ... import sources", sub)
    assert _check("from ...domain import Case", sub) == []


@pytest.mark.parametrize(
    "source",
    [
        "from __future__ import annotations\nimport re, ast\nfrom typing import Self",
        "from pydantic import BaseModel\nimport typing_extensions\nimport pydantic_core",
        "from casescout.domain.cases import Case\nimport casescout.domain.enums",
        "from casescout.domain import Case",
        "from . import cases\nfrom .cases import Case\nfrom .. import domain",
        "from importlib import resources\nresources.files('casescout.domain')",
        "import importlib\nimportlib.import_module('casescout.domain.cases')",
        "import importlib.resources\nimport tomllib",
    ],
)
def test_scanner_allows_legitimate_imports(source):
    assert _check(source) == []


def test_scanner_source_scan_of_real_files_matches_package_resolution():
    init = DOMAIN_DIR / "__init__.py"
    cases = DOMAIN_DIR / "cases.py"
    assert _package_parts(init) == ("casescout", "domain") == _package_parts(cases)
