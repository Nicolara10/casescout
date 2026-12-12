"""LLM wrapper tests: FakeProvider and AnthropicProvider with an injected fake client."""

from __future__ import annotations

import logging
import subprocess
import sys

import pytest
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from casescout.llm import (
    AnthropicProvider,
    FakeProvider,
    LLMError,
    LLMOutputError,
    LLMProvider,
    LLMResult,
)
from llm_helpers import FakeAnthropicClient, response, text_block, tool_use

SECRET = "sk-ant-SYNTHETIC-KEY-0123456789"
USER_TEXT = "My client was evicted on 3 March and the landlord kept the deposit XYZZY-UNIQUE"


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(max_length=10)
    n: int = Field(ge=0, le=5)


TOOL = "submit_Answer"
GOOD = {"label": "ok", "n": 3}
BAD = {"label": "x" * 50, "n": 99}


# --- FakeProvider ------------------------------------------------------------------------------


def test_fake_returns_validated_instance_and_usage():
    p = FakeProvider([GOOD])
    assert isinstance(p, LLMProvider)
    r = p.complete_structured("sys", "usr", Answer, max_tokens=50)
    assert isinstance(r, LLMResult)
    assert r.value == Answer(label="ok", n=3)
    assert r.input_tokens > 0 and r.output_tokens > 0 and r.model == "fake-model"


def test_fake_accepts_model_instances_and_responder():
    p = FakeProvider([Answer(label="a", n=1)])
    assert p.complete_structured("s", "u", Answer, max_tokens=1).value.n == 1
    q = FakeProvider(responder=lambda s, u, t: {"label": u, "n": 0})
    assert q.complete_structured("s", "zz", Answer, max_tokens=1).value.label == "zz"


def test_fake_retries_once_then_succeeds():
    p = FakeProvider([BAD, GOOD])
    r = p.complete_structured("s", "u", Answer, max_tokens=7)
    assert r.value.n == 3
    assert [c.attempt for c in p.calls] == [0, 1]


def test_fake_invalid_after_retry_raises_output_error():
    p = FakeProvider([BAD, BAD])
    with pytest.raises(LLMOutputError) as ei:
        p.complete_structured("s", "u", Answer, max_tokens=7)
    assert len(p.calls) == 2
    assert "xxxx" not in str(ei.value)  # the offending value is not echoed


def test_fake_records_calls_and_asserts_sent():
    p = FakeProvider.always(GOOD)
    p.complete_structured("SYSTEM-A", "USER-B", Answer, max_tokens=99)
    call = p.last_call
    assert (call.system, call.user, call.schema, call.max_tokens) == (
        "SYSTEM-A",
        "USER-B",
        Answer,
        99,
    )
    p.assert_sent(contains=["USER-B"], not_contains=["nope"])
    with pytest.raises(AssertionError):
        p.assert_sent(contains=["nope"])


def test_fake_script_exhausted_is_llm_error():
    with pytest.raises(LLMError):
        FakeProvider().complete_structured("s", "u", Answer, max_tokens=1)


# --- AnthropicProvider -------------------------------------------------------------------------


def make(*responses, **kw):
    client = FakeAnthropicClient(*responses)
    return AnthropicProvider(SECRET, "claude-test", client=client, **kw), client


def test_anthropic_parses_forced_tool_and_captures_usage():
    p, client = make(response(tool_use(TOOL, GOOD), input_tokens=123, output_tokens=45))
    assert isinstance(p, LLMProvider)
    r = p.complete_structured("SYS", USER_TEXT, Answer, max_tokens=64)
    assert r.value == Answer(label="ok", n=3)
    assert (r.input_tokens, r.output_tokens, r.model) == (123, 45, "claude-test")
    (call,) = client.calls
    assert call["model"] == "claude-test" and call["max_tokens"] == 64
    assert call["system"] == "SYS"
    assert call["messages"] == [{"role": "user", "content": USER_TEXT}]
    (tool,) = call["tools"]  # exactly one tool, no others
    assert tool["name"] == TOOL
    assert tool["input_schema"] == Answer.model_json_schema()
    assert call["tool_choice"]["type"] == "tool" and call["tool_choice"]["name"] == TOOL
    assert call["tool_choice"]["disable_parallel_tool_use"] is True


def test_anthropic_retries_once_with_errors_then_succeeds_and_sums_usage():
    p, client = make(
        response(tool_use(TOOL, BAD, "toolu_a"), input_tokens=10, output_tokens=4),
        response(tool_use(TOOL, GOOD, "toolu_b"), input_tokens=30, output_tokens=6),
    )
    r = p.complete_structured("S", "U", Answer, max_tokens=64)
    assert r.value.n == 3
    assert (r.input_tokens, r.output_tokens) == (40, 10)
    retry = client.calls[1]["messages"]
    assert [m["role"] for m in retry] == ["user", "assistant", "user"]
    result = retry[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_a"
    assert result["is_error"] is True
    assert "label" in result["content"] and "xxxxx" not in result["content"]  # no input echo


def test_anthropic_invalid_twice_raises_output_error():
    p, client = make(response(tool_use(TOOL, BAD)), response(tool_use(TOOL, BAD)))
    with pytest.raises(LLMOutputError):
        p.complete_structured("S", "U", Answer, max_tokens=64)
    assert len(client.calls) == 2


def test_anthropic_max_retries_zero_does_not_retry():
    p, client = make(response(tool_use(TOOL, BAD)), max_retries=0)
    with pytest.raises(LLMOutputError):
        p.complete_structured("S", "U", Answer, max_tokens=64)
    assert len(client.calls) == 1


def test_anthropic_missing_tool_call_retries_then_errors():
    p, client = make(response(text_block("sure!")), response(text_block("again")))
    with pytest.raises(LLMOutputError):
        p.complete_structured("S", "U", Answer, max_tokens=64)
    assert "did not call the required tool" in client.calls[1]["messages"][0]["content"]
    p2, _ = make(response(text_block("oops")), response(tool_use(TOOL, GOOD)))
    assert p2.complete_structured("S", "U", Answer, max_tokens=64).value.n == 3


def test_anthropic_ignores_wrong_tool_name():
    p, _ = make(response(tool_use("other_tool", GOOD)), response(tool_use("other_tool", GOOD)))
    with pytest.raises(LLMOutputError):
        p.complete_structured("S", "U", Answer, max_tokens=64)


def test_anthropic_api_failure_becomes_llm_error_without_payload():
    class Boom(Exception):
        status_code = 529

    p, _ = make(Boom(f"overloaded {SECRET} {USER_TEXT}"))
    with pytest.raises(LLMError) as ei:
        p.complete_structured("S", USER_TEXT, Answer, max_tokens=64)
    assert "529" in str(ei.value)
    assert SECRET not in str(ei.value) and USER_TEXT not in str(ei.value)


def test_anthropic_missing_key_is_a_clear_error_at_call_time():
    p = AnthropicProvider(None, "claude-test")  # constructing without a key is fine
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        p.complete_structured("S", "U", Answer, max_tokens=64)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider(SecretStr(""), "m").complete_structured("S", "U", Answer, max_tokens=1)


def test_anthropic_never_logs_key_or_user_text(caplog):
    p, _ = make(response(tool_use(TOOL, BAD)), response(tool_use(TOOL, GOOD)))
    with caplog.at_level(logging.DEBUG, logger="casescout.llm"):
        p.complete_structured("SYSTEM-PROMPT-TEXT", USER_TEXT, Answer, max_tokens=64)
        repr(p)
    assert caplog.records  # something was logged ...
    logged = "\n".join(r.getMessage() for r in caplog.records) + repr(p)
    assert SECRET not in logged and "XYZZY-UNIQUE" not in logged
    assert "SYSTEM-PROMPT-TEXT" not in logged
    assert f"user_chars={len(USER_TEXT)}" in logged  # ... lengths, not text


def test_importing_llm_does_not_import_anthropic_sdk():
    code = (
        "import sys, casescout.llm as m;"
        "m.AnthropicProvider('k', 'm', client=object());"
        "assert 'anthropic' not in sys.modules"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_truncated_reply_fails_fast_without_spending_the_retry():
    p, client = make(
        response(tool_use(TOOL, {"label": "ok"}), stop_reason="max_tokens"),
        response(tool_use(TOOL, GOOD)),
    )
    with pytest.raises(LLMOutputError, match="truncated"):
        p.complete_structured("S", "U", Answer, max_tokens=8)
    assert len(client.calls) == 1


def test_sdk_exception_is_not_chained_but_status_is_kept():
    class Boom(Exception):
        status_code = 429

    p, _ = make(Boom("body with secret"))
    with pytest.raises(LLMError) as ei:
        p.complete_structured("S", "U", Answer, max_tokens=8)
    assert ei.value.__cause__ is None and ei.value.__context__ is None
    assert "Boom" in str(ei.value) and "429" in str(ei.value)
    assert "secret" not in str(ei.value)


def test_system_prompt_is_never_logged(caplog):
    sys_text = "SYSTEM-SECRET-PROMPT"
    p, _ = make(response(tool_use(TOOL, BAD)), response(tool_use(TOOL, GOOD)))
    with caplog.at_level(logging.DEBUG, logger="casescout.llm"):
        p.complete_structured(sys_text, "u", Answer, max_tokens=8)
    assert sys_text not in "\n".join(r.getMessage() for r in caplog.records)


def test_retry_feedback_does_not_echo_values_or_invented_key_names():
    p, client = make(
        response(tool_use(TOOL, {"label": "ok", "n": "INPUTCANARY", "invented_key_zzz": 1})),
        response(tool_use(TOOL, GOOD)),
    )
    p.complete_structured("S", "U", Answer, max_tokens=8)
    feedback = client.calls[1]["messages"][2]["content"][0]["content"]
    assert "INPUTCANARY" not in feedback and "invented_key_zzz" not in feedback
    assert "<extra>" in feedback and "n:" in feedback
