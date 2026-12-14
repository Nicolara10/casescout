"""Static front-end guardrails (ARCHITECTURE §13, §15 ``api`` row). Python-side, no browser.

The page renders untrusted text (case passages, cites, model-influenced fields) under a strict CSP,
so the files themselves are scanned: no HTML-string sinks, no dynamic code, no inline
script/style/handlers, no third-party or non-same-origin resources. These checks are deliberately
blunt: a legitimate change that trips one should be rewritten, not the check loosened.
"""

from __future__ import annotations

import json
import re

import pytest

from casescout.api import errors as api_errors
from casescout.api.errors import BODY_TOO_LARGE, INTERNAL, INVALID_REQUEST, TOO_MANY_REQUESTS
from casescout.api.static import ASSETS, STATIC_DIR
from casescout.domain import DISCLAIMER, ResearchResponse
from casescout.domain.courts import get_courts
from casescout.domain.enums import BasisCode, BindingStatus, GoodLawStatus
from casescout.domain.templates import (
    BASIS_TEMPLATES,
    COLUMN_TITLES,
    CONDITION_TEMPLATES,
    EXCERPT_TEMPLATE,
    FRAMING_TEMPLATES,
    GOOD_LAW_TEMPLATES,
    NESTED_TEMPLATE,
    PART_HEADINGS,
    PLURALITY_TEMPLATE,
    STANCE_TEMPLATES,
    STATUS_TEMPLATES,
)

INDEX = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
CSS = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

# Written without the literal words in this file's own scan targets being an issue: these are
# patterns, the scan targets are the web files.
FORBIDDEN_JS = {
    "innerHTML": r"innerHTML",
    "outerHTML": r"outerHTML",
    "insertAdjacentHTML": r"insertAdjacent",
    "document.write": r"document\s*\.\s*write",
    "eval": r"\beval\s*\(",
    "Function constructor": r"\bFunction\s*\(",
    "string timer": r"\bset(?:Timeout|Interval)\s*\(\s*[\"'`]",
    "srcdoc": r"srcdoc",
    "createContextualFragment": r"createContextualFragment",
    "DOMParser": r"DOMParser",
    "dynamic import": r"\bimport\s*\(",
    "importScripts": r"importScripts",
    "setAttribute": r"setAttribute",
    "script creation": r"createElement\(\s*[\"'](?:script|style|link|iframe|object|embed|base)",
    "other transports": r"XMLHttpRequest|WebSocket|EventSource|sendBeacon|postMessage",
    "javascript: url": r"javascript\s*:",
    "data: url": r"\bdata\s*:",
    "window.open": r"window\s*\.\s*open",
    "location assignment": r"\blocation\s*(?:\.\s*(?:href|assign|replace))?\s*=[^=]",
}


def test_exactly_the_listed_files_are_in_the_static_dir():
    on_disk = {p.name for p in STATIC_DIR.iterdir()}
    assert on_disk == {a.filename for a in ASSETS}
    assert all(p.is_file() and not p.is_symlink() for p in STATIC_DIR.iterdir())


@pytest.mark.parametrize(("name", "pattern"), sorted(FORBIDDEN_JS.items()))
def test_js_has_no_dangerous_sinks(name, pattern):
    hits = [m.group(0) for m in re.finditer(pattern, JS)]
    assert not hits, f"{name}: {hits}"


def test_js_builds_the_dom_with_textcontent():
    assert "textContent" in JS and "createElement" in JS


def test_js_only_talks_to_its_own_origin():
    fetches = re.findall(r"\bfetch\s*\(\s*([^,)]*)", JS)
    assert fetches == ['"/research"']
    # The one absolute URL literal is the fixed CourtListener origin used to build case links.
    # (The statute-link check parses a URL and compares its host; it contains no literal.)
    assert [u for u in re.findall(r"https?://[^\s\"')]+", JS)] == ["https://www.courtlistener.com"]
    assert 'protocol !== "https:"' in JS and "STATUTE_HOSTS" in JS


def test_only_known_href_assignments():
    assert re.findall(r"\.\s*(?:href|src|action)\s*=", JS) == [".href ="]
    assert JS.count("a.href = href") == 1  # inside externalLink, fed only by the two safe builders


def test_html_has_no_inline_code_or_third_party_resources():
    assert not re.search(r"<script(?![^>]*\bsrc=)", INDEX, re.I), "inline <script>"
    assert not re.search(r"<style", INDEX, re.I), "inline <style>"
    assert not re.search(r"\sstyle\s*=", INDEX, re.I), "inline style attribute"
    assert not re.search(r"\son[a-z]+\s*=", INDEX, re.I), "inline event handler"
    assert not re.search(r"javascript\s*:|data\s*:|srcdoc", INDEX, re.I)
    assert not re.search(
        r"https?://|(?<![\w:])//[a-z]", INDEX, re.I
    ), "absolute / protocol-relative"
    assert not re.search(r"<(?:iframe|object|embed|base|meta\s+http-equiv)", INDEX, re.I)
    refs = re.findall(r"""\b(?:src|href|action)\s*=\s*["']([^"']*)["']""", INDEX, re.I)
    assert sorted(refs) == ["/static/app.css", "/static/app.js"]
    assert not re.search(r"\saction\s*=|\sformaction\s*=", INDEX, re.I)


def test_css_loads_nothing_and_has_no_script_hooks():
    assert not re.search(r"@import|url\s*\(|https?:|//[a-z]|expression\s*\(|javascript:", CSS, re.I)
    assert "@font-face" not in CSS


def test_the_disclaimer_is_in_the_page_and_pinned_visible():
    assert DISCLAIMER in INDEX
    assert re.search(r"\.disclaimer\s*\{[^}]*position:\s*sticky", CSS, re.S)
    assert not re.search(r"\.disclaimer[^{]*\{[^}]*display:\s*none", CSS, re.S)


def test_input_limits_are_mirrored_in_the_form():
    assert re.search(r'<textarea[^>]*maxlength="4000"', INDEX)
    assert re.search(r'<input[^>]*id="side"[^>]*maxlength="200"', INDEX)


def test_the_two_columns_are_labelled_model_assessed_and_never_supports():
    # Step 18d (D4): the columns say what they are, and the page never asserts that a case
    # "supports" anything (a stance is the model's opinion). The wording lives in the templates.
    assert js_map("COLUMN_TITLES") == COLUMN_TITLES
    assert COLUMN_TITLES == {
        "SUPPORT": "May help you (model-assessed)",
        "OPPOSE": "Opposing side may cite (model-assessed)",
    }
    assert "Supports you" not in JS and "Opposing side would cite" not in JS
    prose = [
        v
        for table in (
            "COLUMN_TITLES",
            "EMPTY_TEXT",
            "STANCE_TEXT",
            "EXCERPT_TEXT",
            "PART_HEADINGS",
            "FRAMING_TEXT",
            "FRAMING_LABELS",
        )
        for v in js_map(table).values()
    ]
    assert not [t for t in prose if re.search(r"\bsupport(?:s|ing)?\b", t, re.I)]


# -- parsing the JS tables by name, so a swapped or misfiled entry fails ----------------------

_PAIR = re.compile(r"""([A-Za-z0-9_]+)\s*:\s*("(?:[^"\\]|\\.)*")""")


def strip_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"(?<!:)//[^\n]*", "", source)


def js_map(name: str, source: str = JS) -> dict[str, str]:
    """``var NAME = { KEY: "text", ... };`` -> ``{KEY: text}`` (string values only)."""
    code = strip_comments(source)
    match = re.search(rf"\bvar {name} = \{{(.*?)\n  \}};", code, re.S)
    assert match, f"no table named {name} in app.js"
    pairs = _PAIR.findall(match.group(1))
    assert pairs, name
    out: dict[str, str] = {}
    for key, literal in pairs:
        assert key not in out, f"{name}: duplicate key {key}"
        out[key] = json.loads(literal)
    return out


def template_table(table) -> dict[str, str]:
    return {getattr(code, "value", code): text for code, text in table.items()}


TEXT_TABLES = {
    "STANCE_TEXT": STANCE_TEMPLATES,
    "FRAMING_TEXT": FRAMING_TEMPLATES,
    "PART_HEADINGS": PART_HEADINGS,
    "STATUS_TEXT": STATUS_TEMPLATES,
    "BASIS_TEXT": BASIS_TEMPLATES,
    "CONDITION_TEXT": CONDITION_TEMPLATES,
    "GOOD_LAW_TEXT": GOOD_LAW_TEMPLATES,
}


@pytest.mark.parametrize("name", sorted(TEXT_TABLES))
def test_js_text_tables_equal_the_server_templates_key_by_key(name):
    assert js_map(name) == template_table(TEXT_TABLES[name])


def test_excerpt_text_equals_the_excerpt_templates():
    assert js_map("EXCERPT_TEXT") == {
        "VERIFIED": EXCERPT_TEMPLATE,
        "PLURALITY": PLURALITY_TEMPLATE,
        "NESTED": NESTED_TEMPLATE,
    }
    assert js_map("FRAMING_TEXT").keys() == js_map("FRAMING_LABELS").keys()


def test_role_and_nested_tables_cover_their_enums():
    from casescout.domain import NestedStatus, WritingRole

    assert set(js_map("ROLE_LABELS")) == set(js_map("ROLE_CLASSES")) == {"COURT", "PLURALITY"}
    assert set(js_map("ROLE_LABELS")) <= {r.value for r in WritingRole}
    assert set(js_map("NESTED_LABELS")) == {s.value for s in NestedStatus}
    assert js_map("NESTED_LABELS")["NOT_CHECKED"] == "not independently checked"
    for cls in [
        *js_map("ROLE_CLASSES").values(),
        "chip-framing",
        "nested-unchecked",
        "part-assessment",
    ]:
        assert re.search(rf"\.{re.escape(cls)}\s*\{{", CSS), f"{cls} has no CSS rule"


def test_a_swapped_or_misfiled_label_fails_the_drift_check():
    a, b = BASIS_TEMPLATES[BasisCode.SISTER_DCA], BASIS_TEMPLATES[BasisCode.OWN_DISTRICT_DCA]
    swapped = (
        JS.replace(json.dumps(a), "@@")
        .replace(json.dumps(b), json.dumps(a))
        .replace("@@", json.dumps(b))
    )
    assert swapped != JS
    assert js_map("BASIS_TEXT", swapped) != template_table(BASIS_TEMPLATES)
    assert js_map("BASIS_TEXT") == template_table(BASIS_TEMPLATES)


def test_label_and_class_tables_cover_exactly_the_enums_and_pair_correctly():
    binding = {m.value for m in BindingStatus}
    good_law = {m.value for m in GoodLawStatus}
    assert set(js_map("STATUS_LABELS")) == set(js_map("STATUS_CLASSES")) == binding
    assert set(js_map("GOOD_LAW_LABELS")) == set(js_map("GOOD_LAW_CLASSES")) == good_law
    assert js_map("STATUS_LABELS") == {
        "BINDING": "Binding",
        "PRESUMPTIVELY_FOLLOWED": "Presumptively followed",
        "PERSUASIVE": "Persuasive only",
        "UNDETERMINED": "Binding effect undetermined",
    }
    assert js_map("STATUS_CLASSES") == {
        "BINDING": "badge-binding",
        "PRESUMPTIVELY_FOLLOWED": "badge-presumptive",
        "PERSUASIVE": "badge-persuasive",
        "UNDETERMINED": "badge-undetermined",
    }
    assert js_map("GOOD_LAW_CLASSES") == {
        "NO_NEGATIVE_SIGNAL_FOUND": "chip-clear",
        "POSSIBLE_NEGATIVE_TREATMENT": "chip-caution",
        "UNKNOWN": "chip-unknown",
    }
    assert js_map("GOOD_LAW_LABELS")["POSSIBLE_NEGATIVE_TREATMENT"].startswith("Possible negative")
    for cls in [*js_map("STATUS_CLASSES").values(), *js_map("GOOD_LAW_CLASSES").values()]:
        assert re.search(rf"\.{re.escape(cls)}\s*\{{", CSS), f"{cls} has no CSS rule"


def test_court_names_equal_the_court_registry():
    registry = {cid: info.name for cid, info in get_courts().items()}
    assert js_map("COURT_NAMES") == registry


def emitted_problems() -> dict[str, int]:
    """Every problem ``code -> status`` the API can produce."""
    specs = [INVALID_REQUEST, BODY_TOO_LARGE, TOO_MANY_REQUESTS, INTERNAL]
    specs += [spec for _, spec in api_errors._MAPPING]
    return {spec.code: spec.status for spec in specs}


def test_problem_messages_cover_the_codes_the_api_emits_and_nothing_stale():
    messages = js_map("PROBLEM_MESSAGES")
    emitted = emitted_problems()
    assert set(messages) <= set(emitted), f"stale UI codes: {set(messages) - set(emitted)}"
    status_messages = js_map("STATUS_MESSAGES")
    for code, status in emitted.items():
        covered = code in messages or str(status) in status_messages or status >= 500
        assert covered, f"{code} ({status}) falls through to the generic 4xx text"
    # The API's own client-error codes each have a specific message.
    for code in ("invalid_request", "body_too_large", "too_many_requests", "budget_exhausted"):
        assert code in messages


def test_status_fallbacks_are_neutral_and_only_for_statuses_the_api_uses():
    status_messages = js_map("STATUS_MESSAGES")
    assert set(status_messages) <= {"400", "413", "422", "429", "503"}
    # 503 is not assumed to be a budget problem; only the problem code ``budget_exhausted`` is.
    assert not re.search(r"quota|budget", status_messages["503"], re.I)
    assert "quota" in js_map("PROBLEM_MESSAGES")["budget_exhausted"]
    assert emitted_problems()["budget_exhausted"] == 503


def test_js_reads_fields_that_exist_on_the_response_models():
    from casescout.domain import ResearchResponse as R
    from casescout.domain.cases import Case
    from casescout.domain.issues import Forum, IssueSummary
    from casescout.domain.results import (
        BindingAssessment,
        GoodLawSignal,
        ModelAssessment,
        NestedAuthority,
        RankedCase,
        VerifiedExcerpt,
    )
    from casescout.domain.statutes import CitedStatuteRef, FederalStatute

    top = set(R.model_fields)
    assert {"issue", "supporting", "opposing", "unclassified_candidates", "statutes"} <= top
    assert {"notices", "verification", "usage", "corpus_as_of", "request_id"} <= top
    expected = {
        RankedCase: ["case", "excerpt", "assessment", "binding", "good_law"],
        VerifiedExcerpt: ["span", "role", "context_before", "context_after", "framing", "nested"],
        ModelAssessment: ["stance", "relevance"],
        NestedAuthority: ["start", "end", "status", "cluster_id"],
        Case: ["case_name", "citations", "court_id", "date_filed", "precedential_status"],
        BindingAssessment: ["status", "basis", "conditions"],
        GoodLawSignal: ["status", "caution"],
        IssueSummary: [
            "law_type",
            "forum",
            "forum_provenance",
            "user_side",
            "area_terms",
            "user_input_echo",
        ],
        Forum: ["system", "level", "fl_district", "federal_district", "federal_circuit"],
        FederalStatute: ["kind", "title", "section", "heading", "text", "source_url"],
        CitedStatuteRef: ["citation_text"],
    }
    for model, names in expected.items():
        fields = set(model.model_fields)
        for name in names:
            assert name in fields, (model.__name__, name)
            assert re.search(rf"\b{name}\b", JS), f"app.js never reads {name}"
    for name in ("cluster_id", "fl_district", "volume", "reporter", "page"):
        assert re.search(rf"\b{name}\b", JS), name


def test_response_model_import_is_the_real_one():
    assert ResearchResponse.model_fields["disclaimer"].default == DISCLAIMER


# -- link-safety backstops: always run, even where Node is absent ------------------------------


def function_body(name: str, source: str = JS) -> str:
    code = strip_comments(source)
    match = re.search(rf"\n  function {name}\(.*?\n  \}}\n", code, re.S)
    assert match, f"no function {name}"
    return match.group(0)


def check_case_href_comes_only_from_cluster_id(source: str) -> None:
    code = strip_comments(source)
    assert not re.search(r"\.\s*url\b|\[\s*[\"\']url[\"\']\s*\]", code), "reads a server url field"
    calls = [c.strip() for c in re.findall(r"safeCaseUrl\s*\(([^)]*)\)", code)]
    assert sorted(calls) == ["caseData.cluster_id", "clusterId"]  # the definition and one call
    assert "href =" in code
    assert len(re.findall(r"\bsource_url\b", code)) == 1
    assert re.search(r"safeStatuteUrl\(\s*statute\.source_url\s*\)", code)


def check_statute_host_is_an_exact_allowlist(source: str) -> None:
    code = strip_comments(source)
    body = function_body("safeStatuteUrl", source)
    hosts = re.search(r"var STATUTE_HOSTS = \{(.*?)\};", code, re.S)
    assert hosts
    keys = re.findall(r'"([^"]+)"\s*:\s*true\b', hosts.group(1))
    assert sorted(keys) == ["govinfo.gov", "www.govinfo.gov"]
    assert len(re.findall(r"[A-Za-z0-9_\"]+\s*:", hosts.group(1))) == 2  # nothing else in it
    assert len(re.findall(r"\bSTATUTE_HOSTS\b", code)) == 2  # the definition and the one check
    # hostname is read exactly once, as an own-key lookup in the allowlist.
    assert len(re.findall(r"\bhostname\b", body)) == 1
    assert re.search(r"!\s*has\(\s*STATUTE_HOSTS\s*,\s*parsed\.hostname\s*\)", body)
    assert not re.search(
        r"\.\s*(?:endsWith|startsWith|includes|indexOf|lastIndexOf|match|matchAll|search|test"
        r"|replace|split|slice|substring|substr|toLowerCase)\s*\(",
        body,
    )
    assert not re.search(r"RegExp|(?<![\w)\]\"\'/])/(?![/*])[^/\n]+/[a-z]*", body), "pattern match"
    assert re.search(r"hasOwnProperty\s*\.\s*call", function_body("has", source))


def test_the_case_href_is_built_only_from_cluster_id():
    check_case_href_comes_only_from_cluster_id(JS)


def test_a_nested_citation_link_goes_through_the_same_safe_builder():
    code = strip_comments(JS)
    # the one nested link is built by caseLink from a numeric id (never a server url or text)
    assert len(re.findall(r"caseLink\(\s*\{\s*cluster_id:\s*n\.cluster_id\s*\}", code)) == 1
    assert len(re.findall(r"\bsafeCaseUrl\s*\(", code)) == 2  # the definition and ONE call


def test_the_statute_host_check_is_an_exact_allowlist_membership_test():
    check_statute_host_is_an_exact_allowlist(JS)


@pytest.mark.parametrize(
    "mutant",
    [
        ("var href = safeCaseUrl(caseData.cluster_id);", "var href = caseData.url;"),
        (
            "var href = safeCaseUrl(caseData.cluster_id);",
            'var href = caseData["url"] || safeCaseUrl(caseData.cluster_id);',
        ),
    ],
)
def test_backstop_catches_a_case_href_taken_from_the_server(mutant):
    old, new = mutant
    assert old in JS
    with pytest.raises(AssertionError):
        check_case_href_comes_only_from_cluster_id(JS.replace(old, new))


@pytest.mark.parametrize(
    "loosened",
    [
        "!parsed.hostname.endsWith('govinfo.gov')",
        "!parsed.hostname.includes('govinfo.gov')",
        "parsed.hostname.indexOf('govinfo.gov') === -1",
        "!/govinfo\\.gov/.test(parsed.hostname)",
        "!parsed.hostname.match(/govinfo/)",
        "!parsed.hostname.startsWith('www.govinfo')",
        "!parsed.hostname.toLowerCase().length",
        "!has(STATUTE_HOSTS, parsed.hostname) && !parsed.host.endsWith('.gov')",
    ],
)
def test_backstop_catches_a_loosened_statute_host_check(loosened):
    old = "!has(STATUTE_HOSTS, parsed.hostname)"
    assert old in JS
    with pytest.raises(AssertionError):
        check_statute_host_is_an_exact_allowlist(JS.replace(old, loosened))


def test_backstop_catches_a_widened_allowlist():
    widened = JS.replace('"govinfo.gov": true }', '"govinfo.gov": true, "evil.example": true }')
    assert widened != JS
    with pytest.raises(AssertionError):
        check_statute_host_is_an_exact_allowlist(widened)


# -- small UX / accessibility pins ------------------------------------------------------------


def test_statute_heading_is_written_number_first():
    assert "U.S.C. title" not in JS
    assert re.search(
        r'String\(statute\.title\) \+ " U\.S\.C\. § " \+ String\(statute\.section\)', JS
    )


def test_only_the_status_banner_is_a_live_region():
    assert re.findall(r"<[^>]*aria-live=[^>]*>", INDEX) == [
        '<div id="status" class="banner" role="status" aria-live="polite" hidden>'
    ]
    assert not re.search(r'<section id="results"[^>]*aria-live', INDEX)


def test_a_new_search_clears_the_previous_results_before_the_request():
    body = function_body("onSubmit")
    clearing = re.search(r"clear\(\s*previous\s*\)", body)
    assert clearing and clearing.start() < body.index("fetch(")
