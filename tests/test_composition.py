from __future__ import annotations

import pytest

from casescout.composition import build_issue_extractor, build_llm_provider
from casescout.config import Settings
from casescout.llm import AnthropicProvider, FakeProvider


def settings(monkeypatch, **kwargs) -> Settings:
    for var in ("CASESCOUT_LLM_PROVIDER", "CASESCOUT_LLM_MAX_TOKENS", "CASESCOUT_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None, **kwargs)


def test_settings_default_llm_max_tokens(monkeypatch):
    assert settings(monkeypatch).llm_max_tokens == 1024
    with pytest.raises(ValueError):
        settings(monkeypatch, llm_max_tokens=1)


def test_factory_builds_providers_without_a_key(monkeypatch):
    anthropic = build_llm_provider(settings(monkeypatch, llm_provider="anthropic"))
    assert isinstance(anthropic, AnthropicProvider)
    assert isinstance(build_llm_provider(settings(monkeypatch, llm_provider="fake")), FakeProvider)
    with pytest.raises(ValueError):
        build_llm_provider(settings(monkeypatch, llm_provider="gpt"))


def test_extractor_factory_passes_max_tokens(monkeypatch):
    provider = FakeProvider.always(
        {
            "law_type": "FEDERAL",
            "forum": {"system": "FEDERAL", "level": "TRIAL"},
            "user_side": "PLAINTIFF",
            "local_queries": ["alpha", "beta"],
        }
    )
    ex = build_issue_extractor(settings(monkeypatch, llm_max_tokens=300), provider)
    ex.extract("some situation")
    assert provider.last_call.max_tokens == 300
