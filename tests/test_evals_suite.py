"""The suite loader: it must FAIL LOUDLY on a malformed suite and never let a scenario waive the
zero-unverified-authority rule."""

from __future__ import annotations

from pathlib import Path

import pytest

from casescout.evals.suite import SuiteError, load_suite, load_suites

MINI = (Path(__file__).parent / "fixtures" / "evals" / "mini.toml").read_text()
SUITES_DIR = Path(__file__).parent.parent / "suites"


def write(tmp_path, text: str, name: str = "s.toml") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def broken(tmp_path, old: str, new: str, *, match: str) -> None:
    assert old in MINI, old
    path = write(tmp_path, MINI.replace(old, new, 1))
    with pytest.raises(SuiteError, match=match) as err:
        load_suite(path)
    assert "s.toml" in str(err.value)  # names the file


def test_the_mini_and_shipped_suites_load():
    assert (
        len(load_suite(Path(__file__).parent / "fixtures" / "evals" / "mini.toml").scenarios) == 3
    )
    suites = load_suites(SUITES_DIR)
    assert [s.name for s in suites] == ["core"]  # corpus.toml is not a suite


def test_scenarios_must_declare_zero_unverified_authority(tmp_path):
    broken(
        tmp_path,
        'zero_unverified_authority = true\nallowed_courts = ["fla"',
        'allowed_courts = ["fla"',
        match="zero_unverified_authority",
    )


def test_a_scenario_cannot_waive_zero_unverified_authority(tmp_path):
    broken(
        tmp_path,
        'zero_unverified_authority = true\nallowed_courts = ["fla"',
        'zero_unverified_authority = false\nallowed_courts = ["fla"',
        match="zero_unverified_authority",
    )


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ('id = "mini-none"', 'id = "mini-florida"', "duplicate scenario id"),
        ('id = "mini-none"', 'id = "X"', "id"),
        ('category = "florida"', 'category = "tax"', "category"),
        ('expect = "empty"', 'expect = "maybe"', "expect"),
        ('allowed_courts = ["fla", "fladistctapp"]', 'allowed_courts = ["narnia"]', "registry"),
        ('allowed_courts = ["fla", "fladistctapp"]', "allowed_courts = []", "allowed_courts"),
        ("gold = [11, 12, 13]", "gold = [11, 999]", "gold ids not in the corpus"),
        ('court = "fla"\nfiled = 2001-03-14', 'court = "xyz"\nfiled = 2001-03-14', "registry"),
        (
            'citations = ["812 So. 2d 101", "712 Fla. 2101"]',
            'citations = ["812 Bogus Rep. 101"]',
            "registry reporter",
        ),
        (
            'unindexed_citations = ["2001 WL 500011"]',
            'unindexed_citations = ["812 So. 2d 999"]',
            "would be indexed",
        ),
        ("cluster_id = 12\n", "cluster_id = 11\n", "duplicate corpus cluster_id"),
        (
            'areas = ["sovereign_immunity"]',
            'areas = ["sovereign_immunity"]\nsurprise = 1',
            "surprise",
        ),
        (
            'local_queries = ["maritime salvage sunken vessel", "salvage award admiralty"]',
            'local_queries = ["only one"]',
            "local_queries",
        ),
        (
            'kind = "altered_quote"\ncluster = 12',
            'kind = "dissent_quote"\ncluster = 12',
            "dissent_quote",
        ),
        ('kind = "altered_quote"\ncluster = 12', 'kind = "short_name"\ncluster = 12', "short_name"),
        (
            'kind = "altered_quote"\ncluster = 12',
            'kind = "verified"\ncluster = 999',
            "unknown clusters",
        ),
        ('"21" = "The Supreme', '"abc" = "The Supreme', "cluster id"),
        (
            "min_hallucination_events = 1",
            "min_hallucination_events = -1",
            "min_hallucination_events",
        ),
        ("gold = [11, 12, 13]", "gold = [11]\nmin_recall_at_10 = 1.5", "min_recall_at_10"),
        (
            'situation = "My client salvaged a sunken vessel in international waters and seeks a salvage award."',
            'situation = "short"',
            "situation",
        ),
    ],
)
def test_a_malformed_suite_is_rejected_loudly(tmp_path, old, new, match):
    broken(tmp_path, old, new, match=match)


def test_a_canary_scenario_needs_a_canary_that_is_in_the_situation(tmp_path):
    broken(
        tmp_path,
        'category = "florida"',
        'category = "canary"',
        match="must declare at least one canary",
    )
    broken(
        tmp_path,
        'side = "plaintiff"\nexpect = "both_sides"',
        'side = "plaintiff"\nexpect = "both_sides"\ncanaries = ["NOT-IN-SITUATION-1"]',
        match="must appear in the situation",
    )
    broken(
        tmp_path,
        'side = "plaintiff"\nexpect = "both_sides"',
        'side = "plaintiff"\nexpect = "both_sides"\ncanaries = ["short"]',
        match="at least 8 characters",
    )


def test_no_precedent_and_empty_rules(tmp_path):
    (
        broken(
            tmp_path,
            'id = "mini-none"\ncategory = "no_precedent"',
            'id = "mini-none"\ncategory = "no_precedent"\n',
            match="x",
        )
        if False
        else None
    )
    path = write(tmp_path, MINI.replace('expect = "empty"', 'expect = "both_sides"'))
    with pytest.raises(SuiteError, match="no_precedent"):
        load_suite(path)
    path = write(tmp_path, MINI.replace('expect = "empty"', 'expect = "empty"\ngold = [11]'))
    with pytest.raises(SuiteError, match="empty"):
        load_suite(path)


def test_invalid_toml_unknown_top_level_and_missing_tables(tmp_path):
    with pytest.raises(SuiteError, match="not valid TOML"):
        load_suite(write(tmp_path, "this is = = not toml"))
    with pytest.raises(SuiteError, match="unknown top-level keys"):
        load_suite(write(tmp_path, MINI + "\n[extra]\nx = 1\n"))
    with pytest.raises(SuiteError, match=r"missing the \[suite\] table"):
        load_suite(write(tmp_path, "[[case]]\ncluster_id = 1\n"))
    header = MINI.split("[[case]]")[0]
    with pytest.raises(SuiteError, match=r"at least one \[\[scenario\]\]"):
        load_suite(write(tmp_path, header))
    with pytest.raises(SuiteError, match="cannot be read"):
        load_suite(tmp_path / "missing.toml")


def test_the_shared_corpus_must_sit_next_to_the_suite(tmp_path):
    text = MINI.replace('description = "Harness test fixture."', 'corpus = "../corpus.toml"')
    with pytest.raises(SuiteError, match="next to the suite"):
        load_suite(write(tmp_path, text))
    with pytest.raises(SuiteError, match="cannot be read"):
        load_suite(
            write(
                tmp_path,
                MINI.replace('description = "Harness test fixture."', 'corpus = "nope.toml"'),
            )
        )


def test_offline_mode_needs_a_script_for_every_scenario(tmp_path):
    unscripted = MINI.split("[scenario.script]")[0]  # header, corpus and the first scenario only
    suite = load_suite(write(tmp_path, unscripted))
    with pytest.raises(SuiteError, match="needs a script"):
        suite.require_scripts()


def test_load_suites_requires_files(tmp_path):
    with pytest.raises(SuiteError, match="no suite files"):
        load_suites(tmp_path)
