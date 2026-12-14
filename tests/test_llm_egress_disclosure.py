"""Claim M (Step 18a, ARCHITECTURE §1 H7): the description IS sent to the configured model provider.

What this app guarantees is narrower, and tested here: it does NOT additionally copy that text into
logs or telemetry. The model SDK would, if left to its environment: ``ANTHROPIC_LOG=debug`` dumps the
request body (the prompt) through a root handler, and the content-mode tracing variable puts request
and response content on spans for whatever exporter is configured. The provider builds its client
with tracing off and silences the SDK's and the HTTP stack's loggers.

The decisive tests run in a SUBPROCESS, because the SDK reads ``ANTHROPIC_LOG`` at import time, and
each has a CONTROL (the plain SDK, same environment) proving the sink really would have caught the
canary: a locked client that "leaks nothing" is only meaningful next to an unlocked one that does.
Claim S (no source requests) is ``test_source_egress.py``; the two are deliberately separate.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

import httpx2
import pytest
from pydantic import BaseModel

from casescout.composition import build_llm_provider
from casescout.config import Settings
from casescout.llm import AnthropicProvider
from casescout.llm.anthropic_provider import silence_sdk_logging

PROMPT_CANARY = "PROMPT-CANARY-ZQX7731"
RESPONSE_CANARY = "RESPONSE-CANARY-ZQX7731"

_HOSTILE_ENV = {
    "ANTHROPIC_LOG": "debug",
    "ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE": "content",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9",  # an exporter is "configured"
    "OTEL_TRACES_EXPORTER": "otlp",
}

# Runs in a fresh interpreter. ``MODE`` is "locked" (our provider) or "plain" (the bare SDK).
_SCRIPT = r"""
import io, json, logging, sys
import httpx2
import opentelemetry.trace as ot
from opentelemetry.trace import INVALID_SPAN_CONTEXT, NonRecordingSpan, Tracer

MODE, PROMPT, RESPONSE = sys.argv[1:4]

SPANS = []
class RecSpan(NonRecordingSpan):                      # an in-memory span SINK
    def __init__(self, name):
        super().__init__(INVALID_SPAN_CONTEXT)
        self.name, self.attrs = name, {}
        SPANS.append(self)
    def is_recording(self): return True
    def set_attribute(self, key, value): self.attrs[key] = value
    def set_attributes(self, attributes): self.attrs.update(attributes)
    def add_event(self, name, attributes=None, timestamp=None): self.attrs["event:" + name] = attributes
class RecTracer(Tracer):
    def start_span(self, name, context=None, kind=None, attributes=None, links=None,
                   start_time=None, record_exception=True, set_status_on_exception=True):
        span = RecSpan(name); span.attrs.update(attributes or {}); return span
    def start_as_current_span(self, *a, **k): raise NotImplementedError
ot.get_tracer = lambda *a, **k: RecTracer()

RECORDS = []                                           # an in-memory LOG sink on every logger
class Sink(logging.Handler):
    def emit(self, record):
        try: RECORDS.append(record.getMessage())
        except Exception: RECORDS.append(repr(record.msg) + repr(record.args))

import anthropic                                       # (the import is what reads ANTHROPIC_LOG)
import anthropic._tracing as tracing
tracing.trace.get_tracer = ot.get_tracer
sink = Sink(level=logging.DEBUG)
for name in ("", "anthropic", "httpx2", "httpx", "httpcore"):
    logging.getLogger(name).addHandler(sink)

HOSTS = []
def handler(request):
    HOSTS.append(request.url.host)
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
        "content": [{"type": "tool_use", "id": "tu_1", "name": "submit_Out", "input": {"answer": RESPONSE}}],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 3}})
http = httpx2.Client(transport=httpx2.MockTransport(handler))

if MODE == "plain":
    client = anthropic.Anthropic(api_key="sk-test", http_client=http)
    client.messages.create(model="m", max_tokens=5, messages=[{"role": "user", "content": PROMPT}])
    telemetry = client.open_telemetry
else:
    from pydantic import BaseModel
    from casescout.llm import AnthropicProvider
    class Out(BaseModel):
        answer: str
    provider = AnthropicProvider("sk-test", "claude-x", transport=httpx2.MockTransport(handler), max_retries=0)
    got = provider.complete_structured("SYSTEM-PROMPT", PROMPT, Out, max_tokens=50)
    assert got.value.answer == RESPONSE
    telemetry = provider._client.open_telemetry

print(json.dumps({
    "records": RECORDS,
    "spans": [{k: str(v) for k, v in s.attrs.items()} for s in SPANS],
    "hosts": sorted(set(HOSTS)),
    "telemetry": telemetry,
}))
"""


def run_script(mode: str) -> tuple[dict, str]:
    env = {**os.environ, **_HOSTILE_ENV}
    done = subprocess.run(
        [sys.executable, "-I", "-c", _SCRIPT, mode, PROMPT_CANARY, RESPONSE_CANARY],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


def everything(result: dict, stderr: str) -> str:
    return json.dumps(result["records"]) + json.dumps(result["spans"]) + stderr


def test_control_the_plain_sdk_does_leak_the_prompt_in_this_environment():
    """If this fails the sinks are blind and every 'no leak' assertion below proves nothing."""
    result, stderr = run_script("plain")
    assert PROMPT_CANARY in json.dumps(result["records"])  # the log dump of the request body
    assert PROMPT_CANARY in stderr  # ...and on the root handler its import installed
    assert PROMPT_CANARY in json.dumps(result["spans"])  # content-mode span attributes
    assert result["telemetry"]["traces"]["content_mode"] == "content"


def test_with_sdk_debug_logging_and_otlp_env_set_no_log_or_span_carries_the_text():
    result, stderr = run_script("locked")
    blob = everything(result, stderr)
    assert PROMPT_CANARY not in blob and RESPONSE_CANARY not in blob
    assert "SYSTEM-PROMPT" not in blob
    assert result["records"] == []  # not merely scrubbed: nothing was logged at all
    assert result["spans"] == []  # no span was even started


def test_the_client_is_built_with_tracing_and_propagation_explicitly_off():
    result, _stderr = run_script("locked")
    assert result["telemetry"]["traces"]["enabled"] is False
    assert result["telemetry"]["propagation"] is False
    # Explicit option => the SDK read NONE of the ANTHROPIC_OPEN_TELEMETRY* variables set above.
    assert result["telemetry"]["traces"]["content_mode"] == "metadata_only"


def test_the_only_outbound_host_is_the_model_provider():
    result, _stderr = run_script("locked")
    assert result["hosts"] == ["api.anthropic.com"]


# -- in-process: the same lockdown, without the import-time environment ------------------------------


class Out(BaseModel):
    answer: str


def provider_with_mock(monkeypatch) -> tuple[AnthropicProvider, list[str]]:
    for name, value in _HOSTILE_ENV.items():
        monkeypatch.setenv(name, value)
    hosts: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        hosts.append(request.url.host)
        return httpx2.Response(
            200,
            json={
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": "claude-x",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t",
                        "name": "submit_Out",
                        "input": {"answer": RESPONSE_CANARY},
                    }
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    return (
        AnthropicProvider(
            "sk-test", "claude-x", transport=httpx2.MockTransport(handler), max_retries=0
        ),
        hosts,
    )


def test_in_process_the_payload_loggers_are_silenced_whatever_their_prior_state(
    monkeypatch, caplog
):
    for name in ("anthropic", "anthropic._base_client", "httpx2", "httpx", "httpcore"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.DEBUG)  # as ANTHROPIC_LOG=debug would leave them
        lg.propagate = True
    provider, hosts = provider_with_mock(monkeypatch)
    with caplog.at_level(logging.DEBUG):
        provider.complete_structured("SYSTEM", PROMPT_CANARY, Out, max_tokens=20)
    assert hosts == ["api.anthropic.com"]
    assert PROMPT_CANARY not in caplog.text and RESPONSE_CANARY not in caplog.text
    for name in ("anthropic", "anthropic._base_client", "httpx2", "httpx", "httpcore"):
        lg = logging.getLogger(name)
        assert lg.propagate is False and not lg.isEnabledFor(logging.CRITICAL)


def test_silencing_is_idempotent_and_adds_one_null_handler():
    silence_sdk_logging()
    silence_sdk_logging()
    handlers = logging.getLogger("anthropic").handlers
    assert sum(isinstance(h, logging.NullHandler) for h in handlers) == 1


def test_composition_says_the_environment_was_overridden_without_echoing_values(
    monkeypatch, caplog
):
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ANTHROPIC_LOG", "debug")
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
    settings = Settings(_env_file=None, llm_provider="anthropic")
    with caplog.at_level(logging.WARNING, logger="casescout.composition"):
        build_llm_provider(settings)
    text = caplog.text
    assert "ANTHROPIC_LOG" in text and "ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE" in text
    assert "debug" not in text.lower()  # names only, never the values
    assert "content" not in text.replace("CONTENT_MODE", "")


def test_no_warning_when_the_environment_is_clean(monkeypatch, caplog):
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    with caplog.at_level(logging.WARNING, logger="casescout.composition"):
        build_llm_provider(Settings(_env_file=None, llm_provider="anthropic"))
    assert "overridden" not in caplog.text


@pytest.mark.parametrize("name", ["anthropic", "httpx2", "httpcore2", "httpx", "httpcore"])
def test_every_payload_bearing_logger_is_in_the_locked_set(name):
    from casescout.llm.anthropic_provider import _PAYLOAD_LOGGERS

    assert name in _PAYLOAD_LOGGERS


def test_the_sdk_dependency_is_pinned_to_the_reviewed_major_line():
    """The lockdown depends on the SDK's logging/tracing hooks (``open_telemetry``, the ``anthropic``
    and ``httpx2`` loggers). A new major line must be re-reviewed, not picked up silently."""
    import re
    from importlib.metadata import version
    from pathlib import Path

    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert re.search(r'"anthropic>=2\.18,<3"', pyproject)
    assert version("anthropic").split(".")[0] == "2"


# -- FIX 1: the lockdown survives RUNTIME reconfiguration ---------------------------------------------


class Mem(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def reconfigure_sdk_logger_to_debug(name: str = "anthropic._base_client") -> Mem:
    """What a later ``logging.config`` / ``setLevel`` call does: DEBUG, propagating, with a handler."""
    lg = logging.getLogger(name)
    lg.setLevel(logging.DEBUG)
    lg.propagate = True
    lg.handlers[:] = [h for h in lg.handlers if not isinstance(h, logging.NullHandler)]
    mem = Mem()
    lg.addHandler(mem)
    return mem


def raw_sdk_call(provider) -> None:
    """A request straight through the SDK client, bypassing ``complete_structured`` (so the
    per-request re-silencing there cannot be what saves us: the logger's own FILTER must)."""
    provider._client.messages.create(
        model="claude-x", max_tokens=5, messages=[{"role": "user", "content": PROMPT_CANARY}]
    )


def test_reconfiguring_the_sdk_logger_after_the_first_call_does_not_reopen_the_dump(monkeypatch):
    provider, _hosts = provider_with_mock(monkeypatch)
    provider.complete_structured("SYSTEM", "first prompt", Out, max_tokens=20)
    mem = reconfigure_sdk_logger_to_debug()
    root = Mem()
    logging.getLogger().addHandler(root)
    try:
        raw_sdk_call(provider)  # DEBUG is now enabled on the logger: the SDK formats its dump...
        assert mem.messages == [] and root.messages == []  # ...and the filter drops it
        provider.complete_structured("SYSTEM", PROMPT_CANARY, Out, max_tokens=20)
        assert PROMPT_CANARY not in " ".join(mem.messages + root.messages)
    finally:
        logging.getLogger().removeHandler(root)


def test_control_without_the_filter_the_same_reconfiguration_does_leak(monkeypatch):
    """Proves the test above can fail: strip the filter and the prompt appears in the handler."""
    provider, _hosts = provider_with_mock(monkeypatch)
    provider.complete_structured("SYSTEM", "first prompt", Out, max_tokens=20)
    mem = reconfigure_sdk_logger_to_debug()
    logging.getLogger("anthropic._base_client").filters.clear()  # the old level/handler-only design
    raw_sdk_call(provider)
    assert PROMPT_CANARY in " ".join(mem.messages)
    silence_sdk_logging()  # leave the process locked down for the other tests


def test_a_new_http_logger_that_propagates_to_a_root_handler_is_dropped_there(monkeypatch):
    root = Mem()
    logging.getLogger().addHandler(root)
    try:
        silence_sdk_logging()  # attaches the name-based drop to the root handlers present
        logging.getLogger("httpcore").propagate = True  # a later reconfiguration re-routes it
        late = logging.getLogger("httpcore.brand_new_late_logger")
        late.setLevel(logging.DEBUG)
        late.warning("%s", PROMPT_CANARY)
        assert root.messages == []
        logging.getLogger("unrelated.logger").warning("still works")
        assert root.messages == ["still works"]  # only the payload names are dropped
    finally:
        logging.getLogger().removeHandler(root)
        silence_sdk_logging()


# -- FIX 2: the destination is pinned at the transport ---------------------------------------------------

OTHER_ORIGIN = "https://www.govinfo.gov/link/uscode/42/1983"


def tool_response(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "claude-x",
            "content": [
                {"type": "tool_use", "id": "t", "name": "submit_Out", "input": {"answer": "ok"}}
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


class Redirecting:
    """The provider answers with a redirect to another origin; any host that gets a request is
    recorded WITH the headers and body it received."""

    def __init__(self, status: int) -> None:
        self.status = status
        self.seen: list[tuple[str, str, bytes]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.seen.append((request.url.host, request.headers.get("x-api-key", ""), request.content))
        if request.url.host == "api.anthropic.com":
            return httpx2.Response(self.status, headers={"location": OTHER_ORIGIN})
        return tool_response(request)


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_provider_redirect_never_replays_the_prompt_or_the_key_elsewhere(status):
    from casescout.llm import LLMError

    server = Redirecting(status)
    provider = AnthropicProvider(
        "sk-secret-key",
        "claude-x",
        transport=httpx2.MockTransport(server),
        max_retries=0,
        sdk_max_retries=0,
    )
    with pytest.raises(LLMError):  # a redirect is an ordinary request failure
        provider.complete_structured("SYSTEM", PROMPT_CANARY, Out, max_tokens=20)
    assert [host for host, _k, _b in server.seen] == ["api.anthropic.com"]  # no second origin
    assert (
        PROMPT_CANARY.encode() in server.seen[0][2]
    )  # the one request did carry it, to the provider


@pytest.mark.parametrize("status", [307, 308])
def test_control_a_redirect_following_client_does_replay_the_prompt_body(status):
    """Why the pin matters: the SDK's default client follows redirects and replays a 307/308 BODY
    (the prompt) to the origin named in ``Location``. (httpx drops the API-key header on a
    cross-origin hop, so the credential is not what leaks; the prompt is.)"""
    import anthropic

    server = Redirecting(status)
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server))  # SDK default
    client = anthropic.Anthropic(api_key="sk-secret-key", http_client=http, max_retries=0)
    client.messages.create(
        model="m", max_tokens=5, messages=[{"role": "user", "content": PROMPT_CANARY}]
    )
    hosts = [host for host, _k, _b in server.seen]
    assert hosts == ["api.anthropic.com", "www.govinfo.gov"]
    assert PROMPT_CANARY.encode() in server.seen[1][2]


@pytest.mark.parametrize(
    "url",
    [
        "http://api.anthropic.com",
        "https://evil.example.net",
        "https://www.govinfo.gov",
        "https://api.anthropic.com.evil.example.net",
        "https://api.anthropic.com@evil.example.net",
        "https://user:pw@api.anthropic.com",
        "https://api.anthropic.com:8443",
        "https://api.anthropic.com/v1",
        "https://api.anthropic.com/?x=1",
        "https://api.anthropic.com#frag",
        "api.anthropic.com",
        "",
    ],
)
def test_a_base_url_override_to_any_other_origin_is_rejected(url):
    from casescout.llm import LLMError

    with pytest.raises(LLMError, match="exactly https://api.anthropic.com"):
        AnthropicProvider("sk", "claude-x", base_url=url)


@pytest.mark.parametrize("url", ["https://api.anthropic.com", "https://api.anthropic.com/"])
def test_the_pinned_origin_is_accepted(url):
    assert AnthropicProvider("sk", "claude-x", base_url=url)._base_url == (
        "https://api.anthropic.com"
    )


def test_the_environment_cannot_redirect_the_model_destination(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example.net")
    hosts: list[str] = []

    def handler(request):
        hosts.append(request.url.host)
        return tool_response(request)

    provider = AnthropicProvider(
        "sk", "claude-x", transport=httpx2.MockTransport(handler), max_retries=0
    )
    provider.complete_structured("SYSTEM", PROMPT_CANARY, Out, max_tokens=20)
    assert provider._client.base_url.host == "api.anthropic.com"
    assert hosts == ["api.anthropic.com"]


def test_the_production_client_follows_no_redirects_and_trusts_no_ambient_proxy(monkeypatch):
    for name in ("HTTPS_PROXY", "ALL_PROXY", "HTTP_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    provider = AnthropicProvider("sk", "claude-x")  # NO injected transport: the real client
    http = provider._get_client()._client
    assert http.follow_redirects is False
    assert http.trust_env is False
    assert not http._mounts  # the proxy variables produced no proxy transport
    provider._get_client().close()


def test_control_a_default_client_does_pick_up_the_ambient_proxy(monkeypatch):
    import anthropic

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    default = anthropic.DefaultHttpxClient()
    assert default.follow_redirects is True and default._mounts
    default.close()
