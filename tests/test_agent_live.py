"""Live end-to-end run of the agent against the REAL provider and clients (not run in CI)."""

from __future__ import annotations

import os

import pytest

from casescout.agent import ResearchRequest
from casescout.config import Settings
from casescout.domain import DISCLAIMER, ResearchResponse


@pytest.mark.live
def test_live_agent_run_against_real_provider_and_clients(tmp_path):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    from casescout.composition import build_research_agent

    settings = Settings()  # reads the operator's env and .env
    if not settings.metadata_db_file.exists():
        pytest.skip("no local corpus: run `python -m casescout.ingest` first")
    runtime = build_research_agent(settings)
    try:
        situation = (
            "I represent a plaintiff who was injured when a police officer used force during "
            "an arrest in Florida; the defendant officer claims qualified immunity."
        )
        response = runtime.agent.run(ResearchRequest(situation, "PLAINTIFF"))
    finally:
        runtime.close()
    assert isinstance(response, ResearchResponse)
    assert response.disclaimer == DISCLAIMER
    assert response.issue.user_input_echo == situation
    assert response.usage.llm_calls >= 2
    assert ResearchResponse.model_validate(response.model_dump(mode="json")) == response
