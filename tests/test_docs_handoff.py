"""The README, the checklist and ARCHITECTURE stay true to the code (Step 19)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from casescout.config import Settings
from casescout.domain import DISCLAIMER

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
ARCH = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
CHECKLIST = (ROOT / "docs" / "PRE_LIVE_CHECKLIST.md").read_text(encoding="utf-8")
DOCS = {"README.md": README, "ARCHITECTURE.md": ARCH, "PRE_LIVE_CHECKLIST.md": CHECKLIST}


def test_readme_leads_with_the_disclaimer():
    head = "\n".join(README.splitlines()[:14])
    assert "Not legal advice" in head
    assert "does not provide legal advice" in head
    assert DISCLAIMER.startswith("CaseScout is a research aid")  # the in-app text it mirrors


def test_readme_links_the_checklist_and_the_demo():
    assert "docs/PRE_LIVE_CHECKLIST.md" in README
    assert "scripts/demo.py" in README
    assert "PRE_LIVE_CHECKLIST.md" in ARCH


@pytest.mark.parametrize("name", DOCS)
def test_relative_links_resolve(name):
    base = ROOT if name == "README.md" else ROOT / "docs"
    for target in re.findall(r"\]\((?!https?:|#|mailto:)([^)\s#]+)", DOCS[name]):
        assert (base / target).resolve().exists(), f"{name}: broken link {target}"


def test_every_documented_module_command_exists():
    modules = set(re.findall(r"python -m (casescout[\w.]*)", README + CHECKLIST))
    assert {"casescout.ingest", "casescout.serve", "casescout.evals", "casescout.graph"} <= modules
    for module in modules:
        spec = importlib.util.find_spec(module)
        assert spec is not None, module
        if spec.submodule_search_locations is not None:  # a package must be runnable with -m
            assert importlib.util.find_spec(module + ".__main__") is not None, module


def test_every_documented_script_path_exists():
    for path in set(re.findall(r"\b(scripts/[\w./-]+\.py)", README)):
        assert (ROOT / path).is_file(), path


def test_every_documented_setting_is_a_real_setting():
    fields = {name.upper() for name in Settings.model_fields}
    unprefixed = {
        "COURTLISTENER_API_TOKEN",
        "GOVINFO_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    }
    for name, text in {
        "README": README,
        ".env.example": (ROOT / ".env.example").read_text(),
    }.items():
        for var in re.findall(r"\b(CASESCOUT_[A-Z0-9_]+)\b", text):
            if var.endswith("_"):  # a "CASESCOUT_" stem in prose
                continue
            assert var.removeprefix("CASESCOUT_") in fields, f"{name}: {var} is not a setting"
        for var in re.findall(
            r"\b(COURTLISTENER_API_TOKEN|GOVINFO_API_KEY|ANTHROPIC_API_KEY)\b", text
        ):
            assert var in unprefixed


def test_checklist_has_the_three_groups_and_the_seven_live_checks():
    for heading in (
        "## A. Before any real matter",
        "## B. Before paid use",
        "## C. Before any non-loopback exposure",
    ):
        assert heading in CHECKLIST
    section = CHECKLIST.split("### A4.")[1].split("### A5.")[0]
    assert len(re.findall(r"^\d\. ", section, re.M)) == 7


def test_checklist_covers_the_required_items():
    text = CHECKLIST.lower()
    for needle in (
        "authentication",
        "wire retries",
        "tool schema",
        "end-to-end deadline",
        "florida-attorney",
        "fla. l. weekly",
        "first real ingest",
        "first live model run",
        "testserver",
        "/compare",
        "media type",
        "pin the tested dependency",
        "access log",
    ):
        assert needle in text, needle


def test_the_docs_never_claim_what_the_code_does_not_do():
    # No auth, so nothing may say the app can be exposed or that it is authenticated.
    for name, text in DOCS.items():
        assert "confidential mode" not in text.lower() or name == "ARCHITECTURE.md", name
    assert "refused" in README and "no authentication" in README.lower()
    assert "AUTH_IMPLEMENTED" in CHECKLIST and "AUTH_IMPLEMENTED" in ARCH


def test_architecture_describes_the_shipped_shape():
    for needle in (
        "VerifiedExcerpt",
        "ModelAssessment",
        "forum_provenance",
        "FORUM_NOT_CONFIRMED",
        "Reserve before dispatch",
        "attribution fingerprint",
        "`serve`",
        "evals.index_check",
        "NegativeTreatmentSearch",
        "ATTRIBUTION_VERSION`, currently 3",
    ):
        assert needle in ARCH, needle
    # the retired sketches must not come back
    assert "authority.weight`" not in ARCH
    assert "`api_budget`, `schema_version`" not in ARCH
    assert "currently 2;" not in ARCH


def test_readme_qualifies_the_dissent_guarantee_by_the_source_labels():
    flat = " ".join(README.split())
    assert "as far as the source's labels are accurate" in flat
    assert "machine-derived" in flat and "have not yet been verified" in flat
    assert "mislabelled record is only as trustworthy as its label" in flat
    assert "word-for-word quote check still runs" in flat
    assert "PRE_LIVE_CHECKLIST.md" in flat
    # the unqualified claims must not return
    assert "never shown as the court's holding; text is attributed" not in flat
    assert "occurs word for word inside the court's own writing" not in flat


def test_architecture_describes_one_case_per_call_and_no_provider_retry():
    flat = " ".join(ARCH.split())
    assert "[C1…Cn]" not in ARCH and "cluster_id_for" not in ARCH and 'id="C3"' not in ARCH
    assert '<case_text id="C1">' in ARCH
    assert "restricted to the ids shown" in flat
    assert "no provider retry" in flat and "`max_retries=0`" in flat
    assert "One retry, then the item is dropped" not in flat
    assert "after the one re-ask, an LLM error" not in flat
    assert "MODEL-INFERRED" in ARCH.upper() and "Retrieval scope is not binding" in ARCH
    assert "`analysis.{prompts,quotes,excerpt,framing}`" in ARCH


def test_checklist_has_the_review_additions():
    flat = " ".join(CHECKLIST.split())
    for needle in (
        "canonical cluster manifest",
        "cue-scan early-cut",
        "fails loudly under a wheel",
        "(no change needed)",
    ):
        assert needle in flat, needle
    assert "none done" not in flat
