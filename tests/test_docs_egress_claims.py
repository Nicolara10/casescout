"""The two egress claims stay separate in the docs, the page, and the tests (Step 18a).

S (sources, strong): answering a question contacts no case-law or statute source (local-only
sources, default on). M (model provider, disclosed): the description IS sent to the configured
model provider. Nothing may blur them, and nothing may call local-only sources "confidential".
"""

from __future__ import annotations

import re
from pathlib import Path

from casescout.api.static import STATIC_DIR

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
ARCH = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
ENV = (ROOT / ".env.example").read_text(encoding="utf-8")
INDEX = (STATIC_DIR / "index.html").read_text(encoding="utf-8")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def test_every_doc_states_the_sources_claim_and_the_setting():
    for name, text in {"README": README, "ARCHITECTURE": ARCH, ".env.example": ENV}.items():
        assert re.search(r"local[_ -]only[_ ]sources", text, re.I), name
    assert "CASESCOUT_LOCAL_ONLY_SOURCES=true" in ENV  # shipped on
    assert "no network request to courtlistener, govinfo" in squash(README)
    assert "zero** requests to any case-law or statute source" in ARCH


def test_every_doc_states_the_model_provider_disclosure_separately():
    assert "are sent to the model provider you configure" in squash(README)
    assert "provider's own retention terms apply" in squash(README)
    assert "**are sent** to the configured llm provider" in squash(ARCH)
    assert "model provider" in squash(ENV) and "sent to the provider" in squash(ENV)
    # ...and the claim is explicitly NOT stretched to cover it.
    assert "does not change this" in squash(README)
    assert "s does not change m" in squash(ARCH)


def test_the_page_discloses_the_model_provider_next_to_the_input():
    assert "sent to the model provider" in squash(INDEX)


def test_nothing_calls_local_only_sources_confidential_mode():
    for name, text in {"README": README, ".env.example": ENV, "index.html": INDEX}.items():
        assert "confidential mode" not in text.lower(), name
    # ARCHITECTURE mentions the phrase once, only to say it is NOT used.
    [hit] = re.findall(r"[^.|]*confidential mode[^.|]*", ARCH, re.I)
    assert "neither is called" in hit.lower()


def test_each_claim_has_its_own_test_file_and_they_do_not_share_one():
    source = (ROOT / "tests" / "test_source_egress.py").read_text(encoding="utf-8")
    model = (ROOT / "tests" / "test_llm_egress_disclosure.py").read_text(encoding="utf-8")
    assert "zero requests" in source.lower() and "anthropic" not in source.lower()
    assert "claim m" in model.lower() and "build_research_agent" not in model
    assert "tests/test_source_egress.py" in ARCH and "tests/test_llm_egress_disclosure.py" in ARCH


def test_the_pinned_model_origin_and_offline_serving_are_documented():
    for name, text in {"README": README, "ARCHITECTURE": ARCH, ".env.example": ENV}.items():
        assert "https://api.anthropic.com" in text, name
    assert "local_files_only" in ARCH and "provision" in squash(README)
    assert "length only" in squash(ARCH)  # the short `side` is not fingerprinted in logs
