import os

import pytest

from casescout.sources import ApiBudget, BudgetLimits, HttpCache, RemoteQuery
from casescout.sources.courtlistener import CourtListenerClient


@pytest.mark.live
def test_live_search_returns_real_cases(tmp_path):
    token = os.environ.get("COURTLISTENER_API_TOKEN")
    if not token:
        pytest.skip("COURTLISTENER_API_TOKEN not set")
    client = CourtListenerClient.create(
        token=token,
        cache=HttpCache(tmp_path / "c.sqlite3"),
        budget=ApiBudget(tmp_path / "b.sqlite3", BudgetLimits()),
    )
    hits = client.search(RemoteQuery.from_terms(["qualified_immunity"], courts=["ca11"]))
    assert hits
    assert all(h.cluster_id and h.case_name for h in hits)


@pytest.mark.live
def test_live_govinfo_link_service_returns_42_usc_1983(tmp_path):
    """The keyless link service: no GOVINFO_API_KEY needed."""
    from casescout.sources import GovinfoClient

    client = GovinfoClient.create(
        api_key=None,
        cache=HttpCache(tmp_path / "c.sqlite3"),
        budget=ApiBudget(tmp_path / "b.sqlite3", BudgetLimits()),
    )
    section = client.get_usc_section(42, "1983")
    assert section is not None
    assert section.citation == "42 U.S.C. § 1983"
    assert "deprivation of rights" in section.heading
    assert "color of any statute" in section.text
    assert section.edition_year >= 2024 and section.current_through is not None
    assert client.get_usc_section(42, "999999") is None
