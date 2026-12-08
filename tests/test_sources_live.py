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
