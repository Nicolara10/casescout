"""Behavioral tests of ``web/static/app.js``: the real script runs under Node against a stub DOM.

The page renders hostile text and links. Source scans (``test_frontend.py``) pin the shape of the
code; these tests pin what it actually DOES with a malicious server response. They need Node and are
skipped without it; ``test_frontend.py`` holds the always-on source backstops for the link logic.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from casescout.api.static import STATIC_DIR

NODE = shutil.which("node")
HARNESS = Path(__file__).parent / "js_harness.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

EVIL = "<img src=x onerror=alert(1)>"
RID = "req_" + "a" * 32


def case(cluster_id, name="Smith v. Jones"):
    return {
        "cluster_id": cluster_id,
        "case_name": EVIL + name,
        "citations": [{"volume": "1", "reporter": "So. 2d", "page": "2"}],
        "court_id": "fla",
        "date_filed": "2001-01-01",
        "precedential_status": "Published",
        "url": "javascript:alert(1)",  # the server's own field: must never become an href
    }


def excerpt(text=EVIL + " passage", **extra):
    return {
        "span": {"text": text, "start": 0, "end": len(text)},
        "role": "COURT",
        "writing_basis": "TYPED_BY_SOURCE",
        "context_before": {"text": EVIL + " before "},
        "context_after": {"text": EVIL + " after"},
        "framing": [],
        "nested": [],
        "label": EVIL,
        **extra,
    }


def ranked(cluster_id, stance="SUPPORTS_USER", **extra):
    return {
        "case": case(cluster_id),
        "excerpt": extra.pop("excerpt", excerpt()),
        "assessment": {
            "stance": stance,
            "relevance": 0.5,
            "note": EVIL,  # server prose is never rendered: the page uses its own fixed wording
            "method": "model-assessed",
        },
        "binding": {"status": "BINDING", "basis": "SAME_SYSTEM_SUPREME_COURT", "conditions": []},
        "good_law": {"status": "UNKNOWN", "caution": EVIL},
        "authority_note": EVIL,
        **extra,
    }


def statute(section, source_url):
    return {
        "kind": "federal",
        "title": 42,
        "section": section,
        "heading": EVIL,
        "text": EVIL,
        "source_url": source_url,
    }


GOOD_STATUTES = {
    "https://www.govinfo.gov/content/pkg/USCODE-1983/html": "1983",
    "https://govinfo.gov/ok2": "1984",
}
BAD_STATUTE_URLS = [
    "https://govinfo.gov@evil.com/x",
    "https://www.govinfo.gov@evil.com/x",
    "https://govinfo.gov.evil.com/x",
    "https://www.govinfo.gov.evil.com/x",
    "https://evilgovinfo.gov/x",
    "https://evil-www.govinfo.gov/x",
    "https://sub.www.govinfo.gov/x",
    "https://www.govinfo.gov:8443/x",
    "https://user:pw@www.govinfo.gov/x",
    "http://www.govinfo.gov/x",
    "//www.govinfo.gov/x",
    "data:text/html,<script>alert(1)</script>",
    "javascript:alert(1)",
    "ftp://www.govinfo.gov/x",
    "/relative/path",
    "",
    None,
    42,
    "https://" + "a" * 3000 + ".govinfo.gov/x",
]
# Ids that must NOT produce a link (the valid ones are 5, 77 and 12).
BAD_CLUSTER_IDS = ["5", "1/../../evil", -3, 0, 1.5, 1e30, 9007199254740993, None, True, [5], {}]


def malicious_response():
    supporting = [ranked(5)] + [ranked(bad) for bad in BAD_CLUSTER_IDS]
    statutes = [statute(s, u) for u, s in GOOD_STATUTES.items()]
    statutes += [statute(f"x{i}", u) for i, u in enumerate(BAD_STATUTE_URLS)]
    statutes.append({"kind": "cited_ref", "citation_text": EVIL, "text_retrieved": False})
    return {
        "request_id": RID,
        "issue": {
            "law_type": EVIL,
            "forum": {"system": EVIL, "level": "TRIAL"},
            "user_side": EVIL,
            "area_terms": [EVIL],
            "user_input_echo": EVIL,
        },
        "supporting": supporting,
        "opposing": [ranked(77)],
        "unclassified_candidates": [case(12), case(-1)],
        "statutes": statutes,
        "notices": [EVIL],
        "verification": {},
        "usage": {},
        "corpus_as_of": EVIL,
        "disclaimer": EVIL,
    }


def drive(tmp_path, responses, js: Path | None = None, forum: str = "") -> dict:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"responses": responses, "forum": forum}), encoding="utf-8")
    done = subprocess.run(
        [NODE, str(HARNESS), str(js or STATIC_DIR / "app.js"), str(config)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def hostile(tmp_path_factory):
    out = drive(
        tmp_path_factory.mktemp("hostile"),
        [{"ok": True, "status": 200, "body": malicious_response()}],
    )
    return out


def test_the_page_builds_no_active_content_from_hostile_text(hostile):
    assert hostile["sinks"] == []  # no innerHTML / outerHTML / insertAdjacentHTML / setAttribute
    tags = hostile["tags"]
    assert not {"img", "script", "style", "iframe", "object", "embed", "link", "base"} & set(tags)
    assert tags["a"] >= 1 and tags["article"] > 5


def test_hostile_text_is_shown_as_inert_text(hostile):
    shown = hostile["states"][0]["done"]["resultsText"]
    assert EVIL in shown  # visible, but only ever as text content
    assert hostile["states"][0]["done"]["statusText"] == ""


def test_the_only_links_are_numeric_courtlistener_and_https_govinfo(hostile):
    anchors = hostile["states"][0]["done"]["anchors"]
    hrefs = sorted(a["href"] for a in anchors)
    expected = sorted(
        [
            "https://www.courtlistener.com/opinion/5/",
            "https://www.courtlistener.com/opinion/77/",
            "https://www.courtlistener.com/opinion/12/",
            *GOOD_STATUTES,
        ]
    )
    assert hrefs == expected
    for a in anchors:
        assert a["target"] == "_blank" and a["rel"] == "noopener noreferrer"


def test_no_case_link_uses_the_server_url_field_or_a_bad_id(hostile):
    hrefs = [a["href"] for a in hostile["states"][0]["done"]["anchors"]]
    assert not any("javascript" in h or "evil" in h or "alert" in h for h in hrefs)
    case_links = [h for h in hrefs if "courtlistener" in h]
    assert all(h.rsplit("/opinion/", 1)[1].rstrip("/").isdigit() for h in case_links)
    assert len(case_links) == 3  # one per VALID id; every bad id and the url field was dropped


def test_every_bad_statute_url_is_dropped_but_the_statute_is_still_listed(hostile):
    done = hostile["states"][0]["done"]
    for url in BAD_STATUTE_URLS:
        assert not any(a["href"] == url for a in done["anchors"])
    sections = [h for h in done["h3"] if " U.S.C. " in h]
    assert len(sections) == len(GOOD_STATUTES) + len(BAD_STATUTE_URLS)


def test_statute_heading_is_number_first(tmp_path):
    body = {**malicious_response(), "statutes": [statute("1983", "https://www.govinfo.gov/x")]}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": body}])
    assert "42 U.S.C. § 1983" in out["states"][0]["done"]["h3"]


def test_previous_results_are_cleared_when_a_new_search_starts(tmp_path):
    problem = {"code": "internal_error", "status": 500, "title": "x", "detail": "x"}
    out = drive(
        tmp_path,
        [
            {"ok": True, "status": 200, "body": malicious_response()},
            {"ok": False, "status": 500, "body": problem},
        ],
    )
    first, second = out["states"]
    assert first["done"]["resultsChildren"] > 0 and first["done"]["resultsHidden"] is False
    assert second["inFlight"]["resultsChildren"] == 0  # cleared before the request resolves
    assert second["inFlight"]["resultsHidden"] is True
    assert second["inFlight"]["buttonDisabled"] is True
    assert second["done"]["resultsChildren"] == 0  # and nothing stale behind the error
    assert "Something went wrong" in second["done"]["statusText"]
    assert second["done"]["buttonDisabled"] is False


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (422, "invalid_request", "4000 characters"),
        (429, "too_many_requests", "try again in a moment"),
        (503, "budget_exhausted", "quota is used up"),
        (503, "something_new", "temporarily unavailable"),
        (413, "no_ui_text_for_this", "too large"),
        (422, "no_ui_text_for_this", "4000 characters"),
        (500, "internal_error", "Something went wrong"),
        (502, "source_error", "legal source could not be reached"),
    ],
)
def test_errors_show_a_fixed_friendly_message_not_the_body(tmp_path, status, code, expected):
    body = {"code": code, "detail": EVIL, "title": EVIL}
    out = drive(tmp_path, [{"ok": False, "status": status, "body": body}])
    shown = out["states"][0]["done"]["statusText"]
    assert expected in shown and EVIL not in shown


# -- mutation checks: the behavioral tests must fail on a loosened copy of the script ---------


def mutate(tmp_path, old: str, new: str) -> Path:
    source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert source.count(old) == 1, old
    path = tmp_path / "mutant.js"
    path.write_text(source.replace(old, new), encoding="utf-8")
    return path


def link_hrefs(tmp_path, js: Path) -> list[str]:
    body = {"ok": True, "status": 200, "body": malicious_response()}
    out = drive(tmp_path, [body], js)
    return sorted(a["href"] for a in out["states"][0]["done"]["anchors"])


CLEAN_HREFS = sorted(
    [
        "https://www.courtlistener.com/opinion/5/",
        "https://www.courtlistener.com/opinion/77/",
        "https://www.courtlistener.com/opinion/12/",
        *GOOD_STATUTES,
    ]
)


def test_the_check_notices_a_case_link_taken_from_the_server_url_field(tmp_path):
    js = mutate(
        tmp_path,
        "var href = safeCaseUrl(caseData.cluster_id);",
        "var href = typeof caseData.url === 'string' ? caseData.url : safeCaseUrl(caseData.cluster_id);",
    )
    assert link_hrefs(tmp_path, js) != CLEAN_HREFS


@pytest.mark.parametrize(
    "loosened",
    [
        "!parsed.hostname.endsWith('govinfo.gov')",
        "!parsed.hostname.includes('govinfo.gov')",
        "parsed.hostname.indexOf('govinfo.gov') === -1",
        "!/govinfo\\.gov/.test(parsed.hostname)",
        "!parsed.hostname.startsWith('www.govinfo') && !parsed.hostname.endsWith('.gov')",
        "false",
    ],
)
def test_the_check_notices_a_loosened_statute_host_check(tmp_path, loosened):
    js = mutate(tmp_path, "!has(STATUTE_HOSTS, parsed.hostname)", loosened)
    assert link_hrefs(tmp_path, js) != CLEAN_HREFS


def test_the_check_notices_a_dropped_scheme_check(tmp_path):
    js = mutate(tmp_path, 'parsed.protocol !== "https:" ||', "")
    assert link_hrefs(tmp_path, js) != CLEAN_HREFS


def test_the_clean_script_passes_the_same_comparison(tmp_path):
    assert link_hrefs(tmp_path, STATIC_DIR / "app.js") == CLEAN_HREFS


# -- statute currency (Step 18a) ---------------------------------------------------------------------


def currency_response(*statutes):
    return {**malicious_response(), "statutes": list(statutes)}


def test_the_statute_block_shows_the_edition_and_current_through_date(tmp_path):
    good = {
        **statute("1983", "https://www.govinfo.gov/content/pkg/USCODE-1983/html"),
        "heading": "Civil action",
        "text": "body",
        "edition_year": 2024,
        "current_through": "2025-01-03",
    }
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": currency_response(good)}])
    assert "Edition 2024; current through 2025-01-03." in out["states"][0]["done"]["resultsText"]


def test_unknown_currency_is_said_not_implied(tmp_path):
    base = statute("1983", "https://www.govinfo.gov/content/pkg/USCODE-1983/html")
    bare = {**base, "heading": "h", "text": "t"}  # no edition, no current_through
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": currency_response(bare)}])
    text = out["states"][0]["done"]["resultsText"]
    assert "Edition unknown; currency unknown. Confirm the current text." in text


@pytest.mark.parametrize(
    "hostile", [EVIL, "2025-01-03<script>", "2025-1-3", 20250103, None, {"x": 1}, ["2025-01-03"]]
)
def test_a_hostile_or_malformed_currency_value_is_never_displayed(tmp_path, hostile):
    base = statute("1983", "https://www.govinfo.gov/content/pkg/USCODE-1983/html")
    odd = {**base, "heading": "h", "text": "t", "edition_year": hostile, "current_through": hostile}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": currency_response(odd)}])
    done = out["states"][0]["done"]
    assert "currency unknown. Confirm the current text." in done["resultsText"]
    assert "current through" not in done["resultsText"]  # the malformed date was not shown
    assert out["sinks"] == []  # still text sinks only


# -- Step 18b: the optional court selection ----------------------------------------------------


def _sent_body(out: dict) -> dict:
    [request] = out["fetched"]
    return json.loads(request["body"])


def test_the_form_sends_the_selected_court_or_null(tmp_path):
    ok = [{"ok": True, "status": 200, "body": {"issue": {}, "notices": []}}]
    picked = drive(tmp_path, ok, forum="FED_CA11")
    assert _sent_body(picked)["forum"] == "FED_CA11"
    blank = drive(tmp_path, ok)
    assert _sent_body(blank)["forum"] is None  # "Not specified" is null, never ""


def _issue_response(provenance: str) -> dict:
    return {
        "notices": [],
        "issue": {
            "law_type": "FEDERAL",
            "user_side": "PLAINTIFF",
            "area_terms": [],
            "user_input_echo": "x",
            "forum_provenance": provenance,
            "forum": {
                "system": "FEDERAL",
                "level": "APPELLATE",
                "fl_district": None,
                "federal_district": None,
                "federal_circuit": "ca11" if provenance == "USER_SELECTED" else None,
            },
        },
    }


@pytest.mark.parametrize(
    ("provenance", "label"),
    [("USER_SELECTED", "(you selected)"), ("MODEL_INFERRED", "(not confirmed)")],
)
def test_the_page_says_whether_the_forum_was_selected(tmp_path, provenance, label):
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": _issue_response(provenance)}])
    text = out["states"][-1]["done"]["resultsText"]
    assert label in text
    assert ("(not confirmed)" in text) == (provenance != "USER_SELECTED")


# -- Step 18d: two separate parts, a labelled assessment, flags and nested citations -----------------


def one_card(tmp_path, item, side="supporting"):
    body = {**_issue_response("USER_SELECTED"), side: [item]}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": body}])
    return out, out["states"][-1]["done"]


def parts(done):
    return [m for m in done["marked"] if m["cls"].startswith("part ")]


def test_a_card_has_two_separate_parts_and_the_assessment_is_labelled(tmp_path):
    out, done = one_card(tmp_path, ranked(5, excerpt=excerpt("The court held X on this record.")))
    excerpt_part, assessment_part = parts(done)
    assert "part-excerpt" in excerpt_part["cls"] and "part-assessment" in assessment_part["cls"]
    # the excerpt part holds the court's text and the proof statement, never the stance
    assert "The court held X on this record." in excerpt_part["text"]
    assert "word for word" in excerpt_part["text"]
    assert "Model assessment" not in excerpt_part["text"]
    # the assessment part is labelled model-assessed and does not repeat the excerpt text
    assert "Model assessment (not verified)" in assessment_part["text"]
    assert "appears to favor your position" in assessment_part["text"]
    assert "The court held X" not in assessment_part["text"]
    assert out["sinks"] == []


def test_the_columns_are_titled_model_assessed(tmp_path):
    _out, done = one_card(tmp_path, ranked(5))
    assert done["h2"][1:3] == [
        "May help you (model-assessed)",
        "Opposing side may cite (model-assessed)",
    ]
    assert "Supports you" not in done["resultsText"]


def test_server_prose_for_the_assessment_is_never_rendered(tmp_path):
    _out, done = one_card(tmp_path, ranked(5, stance="SUPPORTS_OPPONENT"), side="opposing")
    assert "appears to favor the opposing position" in done["resultsText"]
    assert "supports" not in done["resultsText"].lower().replace("supports_", "")


def test_a_framing_flag_is_shown_as_a_flag_and_a_note(tmp_path):
    item = ranked(5, excerpt=excerpt("an officer is immune", framing=["REJECTION", "NOT_A_CUE"]))
    _out, done = one_card(tmp_path, item)
    chips = [m for m in done["marked"] if "chip-framing" in m["cls"]]
    assert [c["text"] for c in chips] == [
        "Near language the court may reject"
    ]  # unknown cue dropped
    assert "may be rejecting a position" in done["resultsText"]
    assert "may be rejecting a position" in chips[0]["title"]


def test_a_plurality_is_always_labelled_a_plurality(tmp_path):
    item = ranked(5, excerpt=excerpt("A plurality of the court wrote this.", role="PLURALITY"))
    _out, done = one_card(tmp_path, item)
    badges = [m for m in done["marked"] if "badge-plurality" in m["cls"]]
    assert [b["text"] for b in badges] == ["Plurality opinion"]
    assert "not a majority opinion of the court" in done["resultsText"]
    court = one_card(tmp_path, ranked(5))[1]
    assert [m["text"] for m in court["marked"] if "badge-court" in m["cls"]] == [
        "Opinion of the court"
    ]
    assert "plurality" not in court["resultsText"].lower()


def test_an_unknown_role_is_not_shown_as_the_opinion_of_the_court(tmp_path):
    item = ranked(5, excerpt=excerpt("x" * 50, role="DISSENT"))
    _out, done = one_card(tmp_path, item)
    assert "Opinion of the court" not in done["resultsText"]


TEXT = "In Smith v. Jones, 100 F.3d 200, the court so held, and Doe v. Roe agrees."


def nested(start, end, status="NOT_CHECKED", cluster_id=None, kind="CITATION"):
    return {"start": start, "end": end, "kind": kind, "status": status, "cluster_id": cluster_id}


def test_an_unchecked_nested_citation_is_visibly_marked_not_checked_and_never_linked(tmp_path):
    a = TEXT.index("Smith")
    b = TEXT.index("100 F.3d 200") + len("100 F.3d 200")
    item = ranked(5, excerpt=excerpt(TEXT, nested=[nested(a, b)]))
    out, done = one_card(tmp_path, item)
    [mark] = [m for m in done["marked"] if "nested-unchecked" in m["cls"]]
    assert mark["text"] == "Smith v. Jones, 100 F.3d 200"  # (an arbitrary range: the page obeys it)
    assert mark["title"] == "not independently checked"
    [tag] = [m for m in done["marked"] if "nested-tag" in m["cls"]]
    assert "not independently checked" in tag["text"]
    assert "were not independently checked" in done["resultsText"]  # the blanket caveat
    # no link for it (the only anchor is the case's own CourtListener link)
    assert [a["href"] for a in done["anchors"]] == ["https://www.courtlistener.com/opinion/5/"]
    # the excerpt text still reads in order
    assert TEXT in next(m for m in done["marked"] if "excerpt-text" in m["cls"])["text"].replace(
        " [not independently checked]", ""
    )


def test_a_found_nested_citation_links_by_its_numeric_id_only(tmp_path):
    a = TEXT.index("Smith")
    b = a + len("Smith v. Jones, 100 F.3d 200")
    item = ranked(5, excerpt=excerpt(TEXT, nested=[nested(a, b, "IN_CORPUS", 9)]))
    _out, done = one_card(tmp_path, item)
    found = [x for x in done["anchors"] if "nested-found" in x["cls"]]
    assert [(x["href"], x["text"]) for x in found] == [
        ("https://www.courtlistener.com/opinion/9/", "Smith v. Jones, 100 F.3d 200")
    ]
    assert found[0]["target"] == "_blank" and found[0]["rel"] == "noopener noreferrer"


@pytest.mark.parametrize("bad_id", [None, "9", -1, 0, 1.5, "1/../evil", True, [9], {}, 1e30])
def test_a_found_nested_citation_with_a_bad_id_is_not_linked_and_is_marked(tmp_path, bad_id):
    a = TEXT.index("Smith")
    item = ranked(5, excerpt=excerpt(TEXT, nested=[nested(a, a + 10, "IN_CORPUS", bad_id)]))
    _out, done = one_card(tmp_path, item)
    assert [x["href"] for x in done["anchors"]] == ["https://www.courtlistener.com/opinion/5/"]
    assert any("nested-unchecked" in m["cls"] for m in done["marked"])


@pytest.mark.parametrize(
    "bad",
    [
        nested(5, 5),
        nested(-1, 3),
        nested(0, 9999),
        nested(3, 1),
        {"start": "1", "end": "4", "status": "NOT_CHECKED"},
        {"start": 1.5, "end": 4, "status": "NOT_CHECKED"},
        None,
        "a string",
    ],
)
def test_malformed_nested_ranges_are_skipped_not_guessed_at(tmp_path, bad):
    item = ranked(5, excerpt=excerpt(TEXT, nested=[bad]))
    out, done = one_card(tmp_path, item)
    assert not [m for m in done["marked"] if "nested-unchecked" in m["cls"]]
    assert TEXT in next(m for m in done["marked"] if "excerpt-text" in m["cls"])["text"]
    assert out["sinks"] == []


def test_overlapping_nested_ranges_never_duplicate_text(tmp_path):
    item = ranked(5, excerpt=excerpt(TEXT, nested=[nested(3, 20), nested(10, 30)]))
    _out, done = one_card(tmp_path, item)
    body = next(m for m in done["marked"] if "excerpt-text" in m["cls"])["text"]
    assert body.replace(" [not independently checked]", "") == TEXT


def test_the_mutation_that_links_by_server_url_is_still_caught_for_nested(tmp_path):
    js = mutate(
        tmp_path,
        "var link = caseLink({ cluster_id: n.cluster_id }, mention);",
        "var link = externalLink(String(n.url), mention);",
    )
    a = TEXT.index("Smith")
    item = ranked(
        5,
        excerpt=excerpt(
            TEXT, nested=[{**nested(a, a + 10, "IN_CORPUS", 9), "url": "javascript:x"}]
        ),
    )
    body = {**_issue_response("USER_SELECTED"), "supporting": [item]}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": body}], js)
    hrefs = [x["href"] for x in out["states"][0]["done"]["anchors"]]
    clean = ["https://www.courtlistener.com/opinion/5/", "https://www.courtlistener.com/opinion/9/"]
    assert sorted(h for h in hrefs if h) != clean  # the mutant's link is not the safe numeric one
