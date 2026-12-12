"""Fake Anthropic client for provider tests: canned ``tool_use`` responses, no SDK, no network."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def tool_use(name: str, payload: Any, block_id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=payload)


def text_block(text: str = "hello") -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def response(
    *blocks: Any,
    input_tokens: int = 10,
    output_tokens: int = 5,
    model="claude-test",
    stop_reason: str = "tool_use",
):
    return SimpleNamespace(
        content=list(blocks),
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        model=model,
        stop_reason=stop_reason,
    )


class FakeAnthropicClient:
    def __init__(self, *responses: Any) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
