"""End-to-end agent loop on the FAKE provider and fakes (no key, no network)."""

from __future__ import annotations

import json

from agent_helpers import (
    FETCHED_CLUSTER,
    QUOTES,
    RATIONALE,
    SITUATION,
    build,
    walk_strings,
)
from casescout.agent import ResearchRequest
from casescout.domain import (
    DISCLAIMER,
    NOTICE_TEMPLATES,
    BindingStatus,
    FederalStatute,
    ForumChoice,
    NoticeCode,
    ResearchResponse,
    Stance,
)


def run(world, situation: str = SITUATION, side="PLAINTIFF") -> ResearchResponse:
    return world.agent.run(ResearchRequest(situation, side))


def test_happy_path_end_to_end(tmp_path):
    world = build(tmp_path)
    # A court is selected: binding status is only ever stated for a user-selected forum (18b).
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF", ForumChoice.FED_CA11))

    assert isinstance(response, ResearchResponse)
    supporting = {r.case.cluster_id for r in response.supporting}
    opposing = {r.case.cluster_id for r in response.opposing}
    assert supporting == {1, 2} and opposing == {3, 4}
    assert all(r.stance is Stance.SUPPORTS_USER for r in response.supporting)
    assert all(r.stance is Stance.SUPPORTS_OPPONENT for r in response.opposing)
    # verified passages are exact stored substrings of the right case
    for rc in [*response.supporting, *response.opposing]:
        opinion = world.store.get_opinion(rc.passage.opinion_id)
        assert opinion is not None and opinion.cluster_id == rc.case.cluster_id
        assert opinion.text[rc.passage.start : rc.passage.end] == rc.passage.text
        assert rc.passage.text == QUOTES[rc.case.cluster_id]
        assert rc.authority_note and rc.excerpt.label  # template text
        # the two parts are separate: provable excerpt vs a labelled model assessment
        assert rc.excerpt.span is rc.passage or rc.excerpt.span == rc.passage
        assert rc.assessment.note.startswith("Model assessment (not verified)")
        assert rc.assessment.method == "model-assessed"
        assert "supports" not in (rc.assessment.note + rc.authority_note + rc.excerpt.label).lower()
    # binding + good-law present and heuristic
    assert any(r.binding.status is BindingStatus.BINDING for r in response.supporting)
    assert all(r.good_law.method == "heuristic-v1" for r in response.supporting)
    # statutes only from the (fake) govinfo fetch
    assert [type(s) for s in response.statutes] == [FederalStatute]
    assert (response.statutes[0].title, response.statutes[0].section) == (42, "1983")
    # the neutral case is store metadata only; the lookup-confirmed case was fetched + stored
    unclassified = {c.cluster_id for c in response.unclassified_candidates}
    assert 5 in unclassified and FETCHED_CLUSTER in unclassified
    assert world.store.get_case(FETCHED_CLUSTER) is not None
    assert response.disclaimer == DISCLAIMER
    assert response.request_id.startswith("req_") and len(response.request_id) == 36
    assert response.corpus_as_of is not None
    assert response.usage.llm_calls == 1 + 5  # plan + five classify calls
    assert response.usage.input_tokens > 0 and response.usage.output_tokens > 0
    assert response.verification.quotes_verified >= 4
    assert response.verification.hallucination_events == 0
    # a good first pass does not retry: one plan call
    plans = [c for c in world.provider.calls if c.schema.__name__ == "IssueExtraction"]
    assert len(plans) == 1


def test_user_input_echo_is_the_real_situation(tmp_path):
    world = build(tmp_path)
    response = run(world, "Different facts entirely; I represent the plaintiff.")
    assert response.issue.user_input_echo == "Different facts entirely; I represent the plaintiff."


def test_response_has_no_free_text_and_no_rationale(tmp_path):
    world = build(tmp_path)
    response = run(world)
    dump = response.model_dump(mode="json")
    assert RATIONALE not in json.dumps(dump)  # the deferred Step 12 rationale test
    for forbidden in ("local_queries", "statute_hints", "rationale"):
        assert forbidden not in json.dumps(dump)
    # every string leaf is store text, a verified span, a template, the echo, or fixed metadata
    allowed_templates = set(NOTICE_TEMPLATES.values())
    for path, text in walk_strings(dump):
        if path.startswith(".notices"):
            assert text in allowed_templates, (path, text)
        if path.endswith((".authority_note", ".note", ".label")):
            from casescout.domain import is_template_text

            assert is_template_text(text), (path, text)
    assert ResearchResponse.model_validate(dump) == response


def test_no_supporting_precedent_yields_notice_not_error(tmp_path):
    world = build(tmp_path, clusters=(3, 4))  # only opposing-side cases exist
    response = run(world)
    assert response.supporting == [] and {r.case.cluster_id for r in response.opposing} == {3, 4}
    assert NOTICE_TEMPLATES[NoticeCode.NO_SUPPORTING_FOUND] in response.notices


# -- the full provenance walk: EVERY string leaf of the response ---------------------------------


def node_at(dump, tokens):
    node = dump
    for token in tokens:
        node = node[int(token[1:-1])] if token.startswith("[") else node[token]
    return node


def provenance_violations(dump: dict, world, situation: str) -> list[str]:
    """Why each string leaf of ``dump`` is NOT store text, a verified span, a template, the user's
    echo, a closed enum/vocab value, a typed timestamp or a fixed constant (empty = all accounted).
    """
    import re
    from datetime import date, datetime

    from casescout.domain import (
        GOOD_LAW_CAUTION,
        REQUEST_ID_PATTERN,
        BasisCode,
        BindingStatus,
        ConditionCode,
        CourtLevel,
        CourtSystem,
        ForumProvenance,
        FramingCue,
        GoodLawStatus,
        LawType,
        NestedKind,
        NestedPart,
        NestedStatus,
        PrecedentialStatus,
        StatuteParser,
        UserSide,
        WritingBasis,
        WritingRole,
        cluster_url,
        get_vocab,
        is_template_text,
    )

    closed = {  # leaf key -> the closed set it must belong to
        "law_type": set(LawType),
        "user_side": set(UserSide),
        "system": set(CourtSystem),
        "level": set(CourtLevel),
        "forum_provenance": set(ForumProvenance),
        "stance": set(Stance),
        "status": set(BindingStatus) | set(GoodLawStatus) | set(NestedStatus),
        "basis": set(BasisCode),
        "role": set(WritingRole),
        "writing_basis": set(WritingBasis),
        "kind": set(NestedKind),
        "part": set(NestedPart),
        "precedential_status": set(PrecedentialStatus),
    }
    closed_values = {k: {str(v.value) for v in vs} for k, vs in closed.items()}
    conditions = {str(c.value) for c in ConditionCode}

    def iso(text: str) -> bool:
        try:
            datetime.fromisoformat(text)
        except ValueError:
            return False
        return True

    bad: list[str] = []
    for path, text in walk_strings(dump):
        tokens = re.findall(r"[A-Za-z_]+|\[\d+\]", path)
        leaf, parent = tokens[-1], node_at(dump, tokens[:-1])
        grand = tokens[-2] if len(tokens) > 1 else ""
        if path == ".request_id":
            ok = re.fullmatch(REQUEST_ID_PATTERN, text) is not None
        elif path == ".disclaimer":
            ok = text == DISCLAIMER
        elif tokens[0] == "notices":
            ok = text in NOTICE_TEMPLATES.values()
        elif leaf in ("label", "note", "authority_note"):
            ok = is_template_text(text)
        elif grand == "framing":
            ok = text in {str(c.value) for c in FramingCue}
        elif leaf == "caution":
            ok = text == GOOD_LAW_CAUTION
        elif leaf == "method":
            ok = text == ("model-assessed" if grand == "assessment" else "heuristic-v1")
        elif grand == "conditions":
            ok = text in conditions
        elif grand == "area_terms":
            ok = text in get_vocab()
        elif leaf == "user_input_echo":
            ok = text == situation
        elif leaf in ("corpus_as_of", "retrieved_at", "fetched_at"):
            ok = iso(text)
        elif tokens[0] == "statutes" and leaf == "current_through":
            ok = date.fromisoformat(text).isoformat() == text  # a typed date (govinfo's marker)
        elif tokens[0] == "statutes" and leaf == "parser":
            ok = text in {p.value for p in StatuteParser}  # a closed provenance enum
        elif tokens[0] == "statutes":
            # the values themselves are compared with the govinfo fake by the caller
            ok = leaf in {"kind", "heading", "text", "section", "source_url", "citation_text"}
        elif "opinion_id" in parent and leaf == "text":  # a SourceSpan
            opinion = world.store.get_opinion(parent["opinion_id"])
            ok = (
                opinion is not None
                and opinion.cluster_id == parent["cluster_id"]
                and opinion.text[parent["start"] : parent["end"]] == text
            )
        elif "cluster_id" in parent and "case_name" in parent:  # a stored Case
            case = world.store.get_case(parent["cluster_id"])
            expected = {
                "case_name": case.case_name,
                "court_id": case.court_id,
                "url": cluster_url(case.cluster_id),
                "date_filed": case.date_filed.isoformat(),
                "precedential_status": case.precedential_status.value,
            }
            ok = text == expected.get(leaf)
        elif grand.startswith("[") and tokens[-3] == "citations":  # a stored Citation
            case = world.store.get_case(node_at(dump, tokens[:-3])["cluster_id"])
            cite = case.citations[int(grand[1:-1])]
            expected = {
                "volume": cite.volume,
                "reporter": cite.reporter,
                "page": cite.page,
                "status": cite.status.value,
            }
            ok = text == expected.get(leaf)
        elif leaf in closed_values:
            ok = text in closed_values[leaf]
        else:
            ok = False
        if not ok:
            bad.append(f"{path}={text[:60]!r}")
    return bad


def test_every_string_leaf_has_a_provenance(tmp_path):
    world = build(tmp_path)
    response = run(world)
    dump = response.model_dump(mode="json")
    assert len(walk_strings(dump)) > 40  # the walk is not vacuous
    assert provenance_violations(dump, world, SITUATION) == []
    govinfo_text = world.govinfo.sections[(42, "1983")]
    statute = dump["statutes"][0]
    assert (statute["heading"], statute["text"], statute["source_url"]) == (
        govinfo_text.heading,
        govinfo_text.text,
        govinfo_text.source_url,
    )


def test_the_provenance_walk_catches_each_kind_of_leak(tmp_path):
    world = build(tmp_path)
    clean = run(world).model_dump(mode="json")
    base = json.loads(json.dumps(clean))
    assert provenance_violations(base, world, SITUATION) == []

    def tampered(mutate) -> list[str]:
        d = json.loads(json.dumps(clean))
        mutate(d)
        return provenance_violations(d, world, SITUATION)

    assert tampered(lambda d: d["supporting"][0]["case"].update(case_name="An invented v. Case"))
    assert tampered(lambda d: d["supporting"][0]["excerpt"]["span"].update(text="x" * 50))
    assert tampered(lambda d: d.update(notices=["The model thinks you win."]))
    assert tampered(lambda d: d["supporting"][0].update(authority_note="Clearly good law."))
    assert tampered(lambda d: d["supporting"][0]["assessment"].update(note="This supports you."))
    assert tampered(
        lambda d: d["supporting"][0]["excerpt"].update(label="This proves the holding.")
    )
    assert tampered(lambda d: d["supporting"][0]["excerpt"]["framing"].append("A free flag"))
    assert tampered(lambda d: d["supporting"][0]["assessment"].update(method="verified"))
    assert tampered(lambda d: d["issue"].update(user_input_echo="not what the user typed"))
    assert tampered(lambda d: d["opposing"][0]["good_law"].update(caution="Good law."))
    assert tampered(lambda d: d["unclassified_candidates"][0].update(case_name=RATIONALE))
    assert tampered(lambda d: d["issue"]["area_terms"].append("a free term"))
    assert tampered(lambda d: d.update(request_id="req_not-a-real-id"))
