import copy
import dataclasses
from datetime import date
from types import MappingProxyType

import pytest

from casescout.domain.courts import get_courts
from casescout.domain.vocab import get_vocab, load_vocab
from casescout.sources import IngestCapability, InvalidRemoteQuery, RemoteQuery, UnknownTermError
from casescout.sources.remote_query import NEGATIVE_TREATMENT_PHRASES
from conftest import json_response


def terms():
    return RemoteQuery.from_terms(["qualified_immunity"], courts=["ca11"])


def seed(text="qualified immunity", **kw):
    return RemoteQuery.from_operator_seed(IngestCapability.issue(), text, **kw)


def test_starter_vocab_loads_and_is_immutable():
    vocab = get_vocab()
    assert 15 <= len(vocab) <= 30
    assert vocab["qualified_immunity"].phrase == "qualified immunity"
    assert isinstance(vocab, MappingProxyType)
    with pytest.raises(TypeError):
        vocab["evil"] = vocab["qualified_immunity"]  # type: ignore[index]
    assert get_vocab() is vocab  # loaded once


def test_court_registry_is_small_data_and_immutable():
    courts = get_courts()
    assert set(courts) == {"scotus", "ca11", "ca5", "flnd", "flmd", "flsd", "fla", "fladistctapp"}
    assert courts["ca5"].filed_before == date(1981, 10, 1)
    assert courts["fla"].system == "FLORIDA"
    with pytest.raises(TypeError):
        courts["ca9"] = courts["ca11"]  # type: ignore[index]


def test_from_terms_renders_vocab_phrases():
    q = RemoteQuery.from_terms(
        ["qualified_immunity", "excessive_force", "qualified_immunity"],
        courts=["ca11", "fladistctapp"],
        date_range=(date(2000, 1, 1), None),
    )
    assert q.render() == '"qualified immunity" OR "excessive force"'
    assert q.q == q.render()
    assert q.courts == ("ca11", "fladistctapp")
    assert q.filed_after == date(2000, 1, 1) and q.filed_before is None


def test_from_terms_takes_no_caller_supplied_vocabulary(tmp_path):
    path = tmp_path / "v.toml"
    path.write_text('[terms.custom_term]\nphrase = "custom phrase"\n')
    with pytest.raises(TypeError):
        RemoteQuery.from_terms(["custom_term"], vocab=load_vocab(path))  # type: ignore[call-arg]
    with pytest.raises(UnknownTermError):  # and the packaged vocab does not contain it
        RemoteQuery.from_terms(["custom_term"])


@pytest.mark.parametrize(
    "bad_terms",
    [["Jane Doe v. Acme"], ["qualified_immunity", "free text"], ["ZQX-CANARY-7731"], ['" OR 1']],
)
def test_non_vocab_terms_are_rejected(bad_terms):
    with pytest.raises(UnknownTermError):
        RemoteQuery.from_terms(bad_terms)


def test_term_count_bounds():
    with pytest.raises(InvalidRemoteQuery):
        RemoteQuery.from_terms([])
    with pytest.raises(InvalidRemoteQuery):
        RemoteQuery.from_terms(list(get_vocab())[:9])


@pytest.mark.parametrize(
    "court", ["CA11", "ca 11", "ca11 or x", "", "a" * 40, "ca9", "nysd", "ca5 "]
)
def test_courts_must_come_from_the_registry(court):
    with pytest.raises(InvalidRemoteQuery):
        RemoteQuery.from_terms(["standing"], courts=[court])


def test_bad_date_range():
    with pytest.raises(InvalidRemoteQuery):
        RemoteQuery.from_terms(["standing"], date_range=(date(2020, 1, 1), date(2010, 1, 1)))
    with pytest.raises(InvalidRemoteQuery):
        RemoteQuery.from_terms(["standing"], date_range=("2020-01-01", None))  # type: ignore[arg-type]


# -- bypass paths --------------------------------------------------------------------------------


def test_direct_construction_is_refused():
    with pytest.raises(TypeError):
        RemoteQuery("terms", term_ids=("qualified_immunity",))
    with pytest.raises(TypeError):
        RemoteQuery(kind="seed", seed_text="free text from a user")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        RemoteQuery(kind="terms", term_ids=("qualified_immunity",), _key=object())


def test_is_immutable():
    q = terms()
    with pytest.raises(AttributeError):
        q.term_ids = ("evil",)  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"term_ids": ("free text from a user",)},
        {"term_ids": ()},
        {"courts": ("ca9",)},
        {"seed_text": "smuggled text"},
        {"opinion_id": 5},
        {"filed_after": "2020-01-01"},
    ],
)
def test_dataclasses_replace_cannot_smuggle_text(changes):
    with pytest.raises(InvalidRemoteQuery):
        dataclasses.replace(terms(), **changes)


def test_replace_cannot_turn_a_terms_query_into_a_seed_query():
    with pytest.raises(PermissionError):
        dataclasses.replace(terms(), kind="seed", term_ids=(), seed_text="free text")


def test_replace_cannot_turn_a_treatment_query_into_free_text():
    q = RemoteQuery.negative_treatment(5)
    with pytest.raises(InvalidRemoteQuery):
        dataclasses.replace(q, seed_text="free text")
    with pytest.raises(InvalidRemoteQuery):
        dataclasses.replace(q, opinion_id=-3)


def test_copy_renders_identically():
    q = terms()
    assert copy.copy(q).render() == q.render()
    assert copy.deepcopy(q) == q


def test_render_revalidates_at_the_send_boundary():
    q = terms()
    object.__setattr__(q, "term_ids", ("free text from a user",))  # a hostile in-process mutation
    with pytest.raises(UnknownTermError):
        q.render()


def test_search_renders_at_send_boundary_so_a_tampered_query_never_leaves(h):
    q = terms()
    object.__setattr__(q, "term_ids", ("ZQX-CANARY-7731",))
    with pytest.raises(UnknownTermError):
        h.client.search(q)
    assert h.server.requests == []


def test_canary_never_reaches_the_wire_through_terms(h):
    h.server.on("GET", "/api/rest/v4/search/", json_response({"results": []}))
    h.client.search(terms())
    assert "CANARY" not in str(h.server.requests[0].url)


# -- operator seeds need the ingest capability ------------------------------------------------------


def test_operator_seed_requires_the_ingest_capability():
    with pytest.raises(PermissionError):
        RemoteQuery.from_operator_seed(None, "qualified immunity")  # type: ignore[arg-type]
    with pytest.raises(PermissionError):
        RemoteQuery.from_operator_seed(object(), "qualified immunity")  # type: ignore[arg-type]
    with pytest.raises(PermissionError):
        RemoteQuery.from_operator_seed("ingest", "qualified immunity")  # type: ignore[arg-type]


def test_capability_cannot_be_constructed_directly():
    with pytest.raises(TypeError):
        IngestCapability()
    with pytest.raises(TypeError):
        IngestCapability(object())  # type: ignore[arg-type]


def test_operator_seed_with_capability():
    q = seed("qualified immunity", courts=["ca5"], date_range=(None, date(1981, 9, 30)))
    assert q.kind == "seed" and q.filed_before == date(1981, 9, 30)
    assert q.render() == "qualified immunity"
    for bad in ["", "   ", "x" * 501, "line\nbreak"]:
        with pytest.raises(InvalidRemoteQuery):
            seed(bad)


def test_seed_replace_keeps_validation():
    q = seed()
    with pytest.raises(InvalidRemoteQuery):
        dataclasses.replace(q, seed_text="bad\nnewline")
    with pytest.raises(InvalidRemoteQuery):
        dataclasses.replace(q, term_ids=("qualified_immunity",))


# -- negative treatment ---------------------------------------------------------------------------------


def test_negative_treatment_uses_fixed_phrases_and_public_id():
    q = RemoteQuery.negative_treatment(910001)
    assert q.render().startswith("cites:(910001) AND (")
    for phrase in (
        "overrule",
        "overruled",
        "recede from",
        "receded from",
        "abrogate",
        "abrogated",
        "disapprove",
        "disapproved",
        "quash",
        "quashed",
    ):
        assert f'"{phrase}"' in q.render()
    assert len(NEGATIVE_TREATMENT_PHRASES) == 29
    # CourtListener does not stem: every inflection must be in the query
    for phrase in (
        "overrules",
        "overruling",
        "recedes from",
        "receding from",
        "abrogating",
        "disapproving",
        "quashing",
        "vacating",
        "reversing",
    ):
        assert f'"{phrase}"' in q.render()
    for bad in [0, -1, "5", True, None]:
        with pytest.raises(InvalidRemoteQuery):
            RemoteQuery.negative_treatment(bad)  # type: ignore[arg-type]


def test_vocab_loader_rejects_unsafe_phrases(tmp_path):
    bad = tmp_path / "v.toml"
    bad.write_text('[terms.x]\nphrase = "a\\" OR b"\n')
    with pytest.raises(ValueError):
        load_vocab(bad)
    bad.write_text('[terms."Bad Id"]\nphrase = "ok"\n')
    with pytest.raises(ValueError):
        load_vocab(bad)
