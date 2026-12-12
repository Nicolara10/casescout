from __future__ import annotations

from datetime import date, datetime

import pytest

from casescout.domain import CitationStatus, PrecedentialStatus
from casescout.ingest import (
    SeedError,
    case_from_cluster,
    case_from_hit,
    load_seeds,
    parse_precedential,
    plan_queries,
)
from casescout.ingest.mapping import (
    caption_district,
    parse_citation,
    parse_dca_caption,
    parse_fl_district,
    scope_problem,
)
from casescout.ingest.seeds import Seed, parse_seeds
from casescout.sources.models import Cluster
from ingest_helpers import make_hit

# -- precedential status ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Published", PrecedentialStatus.PUBLISHED),
        ("Unpublished", PrecedentialStatus.UNPUBLISHED),
        ("Errata", PrecedentialStatus.ERRATA),
        ("Separate", PrecedentialStatus.SEPARATE),
        ("In-chambers", PrecedentialStatus.IN_CHAMBERS),
        ("Relating-to", PrecedentialStatus.RELATING_TO),
        ("Unknown", PrecedentialStatus.UNKNOWN),
        (" published ", PrecedentialStatus.PUBLISHED),
        ("UNPUBLISHED", PrecedentialStatus.UNPUBLISHED),
        (None, PrecedentialStatus.UNKNOWN),
        ("", PrecedentialStatus.UNKNOWN),
        ("Precedential-ish", PrecedentialStatus.UNKNOWN),
    ],
)
def test_precedential_status_mapping(raw, expected):
    assert parse_precedential(raw) is expected


# -- scope --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("court", "filed", "ok"),
    [
        ("ca11", date(2020, 1, 1), True),
        ("scotus", date(1801, 1, 1), True),
        ("fla", date(1999, 1, 1), True),
        ("ca5", date(1981, 9, 30), True),
        ("ca5", date(1981, 10, 1), False),  # cutoff is exclusive
        ("ca5", date(1990, 1, 1), False),
        ("ca9", date(2000, 1, 1), False),
        ("", date(2000, 1, 1), False),
        (None, date(2000, 1, 1), False),
        ("ca11", None, False),
    ],
)
def test_scope_rules(court, filed, ok):
    assert (scope_problem(court, filed) is None) is ok


# -- citations / districts -------------------------------------------------------------------


def test_parse_citation():
    c = parse_citation("590 So. 2d 1", 5)
    assert (c.volume, c.reporter, c.page) == ("590", "So. 2d", "1")
    assert c.cluster_id == 5 and c.status is CitationStatus.VERIFIED_LOCAL
    assert parse_citation("  12   F.3d   345 ", 5).reporter == "F.3d"
    for bad in ("999 Bogus Rptr. 1", "no digits", "1 U.S.", "123456 U.S. 1", ""):
        assert parse_citation(bad, 5) is None


@pytest.mark.parametrize(
    ("court_id", "name", "expected"),
    [
        ("fladistctapp", "Florida District Court of Appeal, Third District", 3),
        ("fladistctapp", "District Court of Appeal of Florida, Sixth District", 6),
        ("fladistctapp", "FIRST DISTRICT COURT OF APPEAL", 1),
        ("fladistctapp", "Florida District Courts of Appeal", None),
        ("fladistctapp", None, None),
        ("fla", "Supreme Court of Florida, Third District", None),
        ("ca11", "Eleventh Circuit", None),
    ],
)
def test_fl_district(court_id, name, expected):
    assert parse_fl_district(court_id, name) == expected


def test_case_from_hit_maps_every_field():
    hit = make_hit(
        42,
        court_id="fladistctapp",
        court="Florida District Court of Appeal, Fourth District",
        name="  A v. B ",
        status="Published",
        citation=("1 So. 3d 2", "1 So. 3d 2", "7 Weird Rptr. 3"),
        cite_count=None,
    )
    case = case_from_hit(hit, opinion_ids=[1, 2], fetched_at=datetime(2026, 1, 1))
    assert (case.cluster_id, case.case_name, case.court_id) == (42, "A v. B", "fladistctapp")
    assert case.fl_district == 4 and case.cite_count == 0
    assert [str(c) for c in case.citations] == ["1 So. 3d 2"]  # deduped, unknown reporter dropped
    assert case.opinion_ids == [1, 2] and case.url.endswith("/opinion/42/")


@pytest.mark.parametrize(
    "hit",
    [
        make_hit(1, court_id="ca5", date_filed=date(1985, 1, 1)),
        make_hit(2, court_id="nope"),
        make_hit(3, date_filed=None),
        make_hit(4, name=None),
    ],
)
def test_case_from_hit_rejects_out_of_scope(hit):
    with pytest.raises(ValueError):
        case_from_hit(hit, opinion_ids=[1])


def test_case_from_cluster_maps_a_cluster_dto():
    cluster = Cluster.model_validate(
        {
            "id": 77,
            "case_name": "X v. Y",
            "date_filed": "1975-05-05",
            "precedential_status": None,
            "citation_count": 9,
            "citations": [
                {"volume": 500, "reporter": "F.2d", "page": "100", "type": 1},
                {"volume": 1, "reporter": "Nope", "page": "1"},
                {"volume": None, "reporter": "F.2d", "page": "1"},
            ],
            "sub_opinions": [
                "https://www.courtlistener.com/api/rest/v4/opinions/701/",
                "https://www.courtlistener.com/api/rest/v4/opinions/702/",
            ],
        }
    )
    case = case_from_cluster(cluster, court_id="ca5")
    assert case.precedential_status is PrecedentialStatus.UNKNOWN
    assert case.cite_count == 9 and case.opinion_ids == [701, 702]
    assert [str(c) for c in case.citations] == ["500 F.2d 100"]
    with pytest.raises(ValueError):
        case_from_cluster(
            cluster.model_copy(update={"date_filed": date(1990, 1, 1)}), court_id="ca5"
        )


# -- seeds ------------------------------------------------------------------------------------


def test_packaged_starter_seeds_load_and_expand():
    seeds = load_seeds()
    assert len(seeds) >= 5
    covered = {c for s in seeds for c in s.courts}
    assert covered == {"scotus", "ca11", "ca5", "flnd", "flmd", "flsd", "fla", "fladistctapp"}
    for seed in seeds:
        for plan in plan_queries(seed):  # every plan is a valid operator-seed query
            assert plan.courts


def test_plan_queries_gives_ca5_its_own_dated_query():
    plans = plan_queries(Seed("q", ("scotus", "ca5", "fla", "ca11")))
    assert [(p.courts, p.filed_before) for p in plans] == [
        (("scotus", "fla", "ca11"), None),
        (("ca5",), date(1981, 9, 30)),
    ]
    assert len(plan_queries(Seed("q", ("ca5",)))) == 1
    assert [p.courts for p in plan_queries(Seed("q", ("fla",)))] == [("fla",)]


def test_load_seeds_from_a_file(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(
        '[court_groups]\nfed = ["ca11", "scotus"]\nfl = ["fla"]\n'
        '[[seeds]]\nquery = "  negligence  "\ngroups = ["fed", "fl"]\nmax_pages = 3\n'
    )
    (seed,) = load_seeds(path)
    assert seed == Seed("negligence", ("ca11", "scotus", "fla"), 3)
    assert seed.key == "negligence"


@pytest.mark.parametrize(
    "toml",
    [
        "",  # no court_groups
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\ngroups = ["x"]\n',  # no query
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\nquery = " "\ngroups = ["x"]\n',
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\nquery = "q"\ngroups = ["nope"]\n',
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\nquery = "q"\n',
        '[court_groups]\nx = ["ca9"]\n',  # unknown court
        "[court_groups]\nx = []\n",
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\nquery = "q"\ngroups = ["x"]\nmax_pages = 0\n',
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\nquery = "q"\ngroups = ["x"]\nmax_pages = 99\n',
        '[court_groups]\nx = ["ca11"]\n[[seeds]]\nquery = "q"\ngroups = ["x"]\nmax_pages = true\n',
        "not = [valid",
    ],
)
def test_bad_seed_files_are_rejected(tmp_path, toml):
    path = tmp_path / "s.toml"
    path.write_text(toml)
    with pytest.raises(SeedError):
        load_seeds(path)


def test_parse_seeds_accepts_an_empty_seed_list():
    assert parse_seeds({"court_groups": {"x": ["fla"]}}) == []


# -- M4: DCA district from the opinion caption (heuristic; R4 needs real fixtures) ---------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "IN THE DISTRICT COURT OF APPEAL OF THE STATE OF FLORIDA THIRD DISTRICT\n\nJuly 1, 2001",
            3,
        ),
        ("District Court of Appeal of Florida, Fifth District.\n\nNo. 5D01-1", 5),
        ("FIRST DISTRICT COURT OF APPEAL. Appeal from the Circuit Court.", 1),
        ("Sixth District Court of Appeal\n\nOpinion filed 2024", 6),
        ("2nd DCA No. 2D99-1. Appeal from the circuit court.", 2),
        ("Opinion text with no caption at all about the Fourth Amendment.", None),
        ("", None),
        # two districts named in the caption: ambiguous, so unknown rather than a guess
        ("THIRD DISTRICT. We follow the Fifth District in Doe v. Roe.", None),
        # a mention far past the caption window is not caption evidence
        ("x " * 600 + "THIRD DISTRICT", None),
    ],
)
def test_parse_dca_caption(text, expected):
    assert parse_dca_caption(text) == expected


def test_caption_district_requires_agreement_and_a_dca():
    third, none, fifth = "THIRD DISTRICT. Text.", "No caption.", "FIFTH DISTRICT. Text."
    assert caption_district("fladistctapp", [third, none, third]) == 3
    assert caption_district("fladistctapp", [third, fifth]) is None
    assert caption_district("fladistctapp", [none]) is None
    assert caption_district("fla", [third]) is None
    assert caption_district("ca11", [third]) is None


def test_case_from_hit_uses_the_caption_district_only_as_a_fallback():
    named = make_hit(
        1, court_id="fladistctapp", court="Florida District Court of Appeal, Fourth District"
    )
    assert case_from_hit(named, opinion_ids=[1], fl_district=2).fl_district == 4
    bare = make_hit(1, court_id="fladistctapp", court="Florida District Courts of Appeal")
    assert case_from_hit(bare, opinion_ids=[1], fl_district=2).fl_district == 2
    assert case_from_hit(bare, opinion_ids=[1]).fl_district is None
