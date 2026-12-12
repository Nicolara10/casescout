"""Composition root helpers: build collaborators from ``Settings`` (the only place that reads them
for the LLM layer; ``llm`` and ``analysis`` never import ``config``)."""

from __future__ import annotations

from casescout.analysis.issues import IssueExtractor
from casescout.config import Settings
from casescout.llm import AnthropicProvider, FakeProvider, LLMProvider


def build_llm_provider(settings: Settings) -> LLMProvider:
    """``anthropic`` -> ``AnthropicProvider`` (key checked on first call); ``fake`` -> an empty
    ``FakeProvider`` (offline demos). Anything else is a configuration error."""
    name = settings.llm_provider.strip().lower()
    if name == "anthropic":
        return AnthropicProvider(settings.anthropic_api_key, settings.llm_model)
    if name == "fake":
        return FakeProvider()
    raise ValueError(f"unsupported CASESCOUT_LLM_PROVIDER: {settings.llm_provider!r}")


def build_issue_extractor(
    settings: Settings, provider: LLMProvider | None = None
) -> IssueExtractor:
    return IssueExtractor(
        provider if provider is not None else build_llm_provider(settings),
        max_tokens=settings.llm_max_tokens,
    )
