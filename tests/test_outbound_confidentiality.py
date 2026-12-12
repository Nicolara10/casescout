"""Outbound-leak guards: LLM-authored free text (``local_queries``, ``statute_hints``) is local-only.

Remote APIs only ever see curated vocabulary ``TermId``s (ARCHITECTURE §6.2, H7). These tests pin
that end to end and statically, so a future consumer cannot quietly start sending the strings out.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import casescout
from casescout.analysis.issues import IssueExtractor
from casescout.domain import CourtSystem, LawType, get_vocab
from casescout.llm import FakeProvider
from casescout.retrieval import FakeRemoteSearch, HybridRetriever, SearchFilters
from casescout.sources.remote_query import RemoteQuery, UnknownTermError
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from retrieval_helpers import issue as make_issue
from retrieval_helpers import load

CANARY = "CANARY-7f3a-CLIENT-SECRET"
SRC = Path(casescout.__file__).parent


def extraction(**over):
    out = {
        "law_type": "FEDERAL",
        "forum": {"system": "FEDERAL", "level": "TRIAL", "federal_district": "flsd"},
        "user_side": "PLAINTIFF",
        "area_terms": ["qualified_immunity", "standing"],
        "local_queries": [f"{CANARY} excessive force", f"{CANARY} immunity"],
        "statute_hints": [f"{CANARY} 42 U.S.C. 1983"],
    }
    out.update(over)
    return out


@pytest.fixture
def loaded(tmp_path):
    with MetadataStore(tmp_path / "c.sqlite3") as store:
        vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
        load(store, vectors, embedder)
        yield store, vectors, embedder


def test_canary_in_local_queries_and_hints_never_reaches_the_remote(loaded):
    store, vectors, embedder = loaded
    issue = IssueExtractor(FakeProvider([extraction()])).extract("situation text")
    assert CANARY in "".join(issue.local_queries) and CANARY in "".join(issue.statute_hints)

    remote = FakeRemoteSearch()
    retriever = HybridRetriever(store, vectors, embedder, remote, strict=True)
    filters = SearchFilters.from_issue(issue)
    # Wiring the planner's output the intended way: queries local, only vocab ids to the remote.
    result = retriever.search(issue.local_queries, filters, k=5, terms=issue.area_terms)

    assert result.audit.remote_enabled
    assert len(remote.calls) == 1
    sent_terms, sent_filters = remote.calls[0]
    assert sent_terms == ("qualified_immunity", "standing")
    assert set(sent_terms) <= set(get_vocab())
    assert CANARY not in repr(remote.calls)  # not in terms, filters, or anywhere outbound
    assert CANARY not in repr(sent_filters)
    # And the rendered CourtListener query carries only vocabulary phrases.
    q = RemoteQuery.from_terms(sent_terms).q
    assert CANARY not in q and q == '"qualified immunity" OR "Article III standing"'


def test_retriever_ignores_free_text_as_remote_terms_when_none_given(loaded):
    store, vectors, embedder = loaded
    issue = IssueExtractor(FakeProvider([extraction(area_terms=[])])).extract("situation")
    remote = FakeRemoteSearch()
    HybridRetriever(store, vectors, embedder, remote, strict=True).search(
        issue.local_queries, SearchFilters.from_issue(issue), k=5, terms=issue.area_terms
    )
    assert remote.calls == []  # no vocab terms -> no remote call; the strings cannot substitute


def test_remote_query_rejects_free_text_as_terms():
    with pytest.raises(UnknownTermError):
        RemoteQuery.from_terms([f"{CANARY} excessive force"]).render()


def test_search_filters_ignore_local_queries_and_statute_hints():
    base = make_issue(LawType.FEDERAL, CourtSystem.FEDERAL)
    other = base.model_copy(
        update={"local_queries": [f"{CANARY} a", f"{CANARY} b"], "statute_hints": [CANARY]}
    )
    assert SearchFilters.from_issue(base) == SearchFilters.from_issue(other)
    assert CANARY not in repr(SearchFilters.from_issue(other))


# Packages / modules that build or send outbound requests, or feed the remote leg. None of them
# may read the LLM-authored free-text fields. Add a consumer here only after reviewing that it
# keeps the text local.
OUTBOUND_PATHS = [
    SRC / "sources",
    SRC / "retrieval" / "remote.py",
    SRC / "retrieval" / "filters.py",
    SRC / "ingest",
    SRC / "graph",
    SRC / "store",
]
FREE_TEXT = {"local_queries", "statute_hints"}


def _python_files(paths: list[Path]) -> list[Path]:
    return sorted(f for p in paths for f in ([p] if p.is_file() else p.rglob("*.py")))


def _free_text_uses(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in FREE_TEXT:
            found.add(node.attr)
        elif isinstance(node, ast.Constant) and node.value in FREE_TEXT:
            found.add(str(node.value))
        elif isinstance(node, ast.keyword) and node.arg in FREE_TEXT:
            found.add(node.arg)
    return found


def test_outbound_code_never_reads_local_queries_or_statute_hints():
    files = _python_files(OUTBOUND_PATHS)
    assert any(f.name == "remote_query.py" for f in files)  # the guard is not vacuous
    offenders = {
        str(f.relative_to(SRC)): uses
        for f in files
        if (uses := _free_text_uses(f.read_text(encoding="utf-8")))
    }
    assert offenders == {}


def test_free_text_scanner_detects_attribute_keyword_and_key_access():
    assert _free_text_uses("x = issue.local_queries") == {"local_queries"}
    assert _free_text_uses("f(statute_hints=1)") == {"statute_hints"}
    assert _free_text_uses("d['statute_hints']") == {"statute_hints"}
    assert _free_text_uses("x = issue.area_terms") == set()
