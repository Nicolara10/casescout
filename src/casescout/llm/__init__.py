"""Provider-agnostic structured LLM calls (ARCHITECTURE §3). Imports ``domain`` only."""

from casescout.llm.anthropic_provider import AnthropicProvider
from casescout.llm.base import LLMError, LLMOutputError, LLMProvider, LLMResult
from casescout.llm.fake import FakeCall, FakeProvider

__all__ = [
    "AnthropicProvider",
    "FakeCall",
    "FakeProvider",
    "LLMError",
    "LLMOutputError",
    "LLMProvider",
    "LLMResult",
]
