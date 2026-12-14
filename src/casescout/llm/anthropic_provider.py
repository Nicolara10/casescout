"""Anthropic provider: structured output through ONE forced tool (ARCHITECTURE §9).

The model gets exactly one tool whose ``input_schema`` is the pydantic-generated JSON schema, and
``tool_choice`` forces it, so the only thing it can produce is an object for that schema. The
``tool_use`` input is validated with ``schema.model_validate``; on failure the model is re-asked once
with the validation errors (never echoing the offending values), then ``LLMOutputError`` is raised.

The ``anthropic`` SDK is imported lazily (only when a client is actually built), and a ready-made
client can be injected (``client=``), which is how tests run with no SDK call, network, or key.

Log hygiene: only lengths and a short hash of the prompt are logged, never the API key or the
system/user text.

SDK egress hygiene (Step 18a, audit web-H2). The description IS sent to the model provider (claim M,
ARCHITECTURE §1 H7) and this module does not pretend otherwise. What it does guarantee is that THIS
APP does not additionally copy that text into logs or telemetry. The SDK would: ``ANTHROPIC_LOG=debug``
dumps every request body (the prompt) through a root handler its import installs, and
``ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content`` puts request and response content on spans for
any configured exporter. So the client is built with its tracing and propagation explicitly OFF (an
explicit option makes the SDK read none of its ``ANTHROPIC_OPEN_TELEMETRY*`` variables) and the
payload-bearing loggers of the SDK and its HTTP stack are silenced AFTER the SDK is imported (its
import is what reads ``ANTHROPIC_LOG``). Silencing is a level, no propagation, a null handler AND a
drop-everything filter on each logger (``domain.loglock``), re-applied before every request: a later
``setLevel(DEBUG)`` or a handler added to ``anthropic._base_client`` cannot bring the dump back.

Destination pinned at the transport (audit finding 3). The prompt and the credential go to exactly
``ANTHROPIC_ORIGIN`` and nowhere else, whatever the environment says: the client is built with an
EXPLICIT validated https ``base_url`` (so ``ANTHROPIC_BASE_URL`` and profile config are never
consulted), ``follow_redirects=False`` (a 307/308 would otherwise replay the body and the API-key
header to the origin it names, which could be a source host) and ``trust_env=False`` (no ambient
``HTTPS_PROXY``/``ALL_PROXY``/``NO_PROXY``/netrc). A redirect is therefore an ordinary request
failure. A different origin is a construction error, not a setting.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, SecretStr, ValidationError

from casescout.domain.loglock import drop_payload_on_root_handlers, silence_logger_tree
from casescout.llm.base import LLMError, LLMOutputError, LLMResult, T

logger = logging.getLogger("casescout.llm")

_TOOL_NAME_BAD = re.compile(r"[^a-zA-Z0-9_-]")

# Loggers that can carry a request/response body, headers or full URLs: the SDK, its HTTP library
# (``httpx2`` in SDK 2.x, ``httpx`` before) and their transports. Prefixes: children are included.
_PAYLOAD_LOGGERS = ("anthropic", "httpx2", "httpcore2", "httpx", "httpcore", "h2", "hpack")


def silence_sdk_logging() -> None:
    """Make the model SDK and its HTTP stack unable to log, whatever ``ANTHROPIC_LOG`` says.

    Every payload-bearing logger tree gets the three layers of ``domain.loglock``: a level above
    CRITICAL (the SDK never even formats its ``Request options`` dump), no propagation plus a
    ``NullHandler``, and a drop-everything FILTER that survives a later ``setLevel`` /
    ``addHandler`` / ``propagate = True``; and the root handlers drop these names too. Idempotent.
    Call it after the SDK is imported (its import re-reads ``ANTHROPIC_LOG``) and again before each
    request (it is cheap), so anything reconfigured in between is caught."""
    for name in _PAYLOAD_LOGGERS:
        silence_logger_tree(name)
    drop_payload_on_root_handlers(_PAYLOAD_LOGGERS)


# The ONE origin the prompt and credential may be sent to. Pinned; not a setting.
ANTHROPIC_ORIGIN = "https://api.anthropic.com"
_ANTHROPIC_HOST = "api.anthropic.com"


def validate_provider_origin(base_url: str) -> str:
    """``ANTHROPIC_ORIGIN`` iff ``base_url`` is exactly that origin (https, that host, default port,
    no credentials, no path, query or fragment); otherwise ``LLMError`` (value not echoed)."""
    try:
        parts = urlsplit(base_url)
        ok = (
            parts.scheme == "https"
            and parts.hostname == _ANTHROPIC_HOST
            and parts.port in (None, 443)
            and not parts.username
            and not parts.password
            and parts.path in ("", "/")
            and not parts.query
            and not parts.fragment
        )
    except ValueError:
        ok = False
    if not ok:
        raise LLMError(f"model provider base URL must be exactly {ANTHROPIC_ORIGIN}")
    return ANTHROPIC_ORIGIN


# An explicit option: the SDK then reads NONE of its ANTHROPIC_OPEN_TELEMETRY* environment variables
# (traces, content mode, content size), so a stray env var cannot turn payload spans back on.
_OPEN_TELEMETRY_OFF: dict[str, Any] = {"traces": False, "propagation": False}


def _tool_name(schema: type[BaseModel]) -> str:
    return "submit_" + _TOOL_NAME_BAD.sub("_", schema.__name__)[:50]


def _validation_feedback(exc: ValidationError) -> str:
    """Location + message of each error; the offending input values are deliberately omitted."""
    lines = []
    for err in exc.errors(include_input=False, include_url=False, include_context=False)[:10]:
        # model-invented key names are not echoed back
        loc = (
            "<extra>"
            if err["type"] == "extra_forbidden"
            else (".".join(str(p) for p in err["loc"]) or "<root>")
        )
        lines.append(f"- {loc}: {err['msg']}")
    return "The tool input was invalid. Fix these problems and call the tool again:\n" + "\n".join(
        lines
    )


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


class AnthropicProvider:
    """``LLMProvider`` backed by the Anthropic Messages API.

    ``max_retries`` is the number of validation re-asks inside one ``complete_structured`` (default
    1); each is a separate request, so a budget-aware caller that counts one call per invocation
    should pass 0 and re-ask itself. ``timeout`` (seconds, per request) and ``sdk_max_retries``
    (transport retries, e.g. connection errors and 429/5xx) are handed to the SDK client; ``None``
    keeps the SDK defaults (600 s, 2 retries), which are too slow for a request with a wall-clock
    budget.
    """

    def __init__(
        self,
        api_key: SecretStr | str | None,
        model: str,
        *,
        client: Any | None = None,
        max_retries: int = 1,
        timeout: float | None = None,
        sdk_max_retries: int | None = None,
        base_url: str = ANTHROPIC_ORIGIN,
        transport: Any | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")
        if sdk_max_retries is not None and sdk_max_retries < 0:
            raise ValueError("sdk_max_retries must be >= 0")
        self._timeout = timeout
        self._sdk_max_retries = sdk_max_retries
        self._base_url = validate_provider_origin(base_url)
        # A test seam: a transport placed UNDER the production client settings (redirects off, no
        # ambient proxies), so tests exercise the real configuration. None = the real network.
        self._transport = transport
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key or "")
        self.model = model
        self._client = client
        self._max_retries = max_retries

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self.model!r}, api_key=<redacted>)"

    def _get_client(self) -> Any:
        if self._client is None:
            key = self._api_key.get_secret_value()
            if not key:
                raise LLMError(
                    "ANTHROPIC_API_KEY is not set; set it, or use CASESCOUT_LLM_PROVIDER=fake"
                )
            import anthropic  # lazy: not needed for tests/CI that inject a client

            silence_sdk_logging()  # AFTER the import: it is the import that reads ANTHROPIC_LOG
            http_options: dict[str, Any] = {"follow_redirects": False, "trust_env": False}
            if self._transport is not None:
                http_options["transport"] = self._transport
            options: dict[str, Any] = {
                "open_telemetry": dict(_OPEN_TELEMETRY_OFF),
                "base_url": self._base_url,  # explicit: ANTHROPIC_BASE_URL is never consulted
                "http_client": anthropic.DefaultHttpxClient(**http_options),
            }
            if self._timeout is not None:
                options["timeout"] = self._timeout
            if self._sdk_max_retries is not None:
                options["max_retries"] = self._sdk_max_retries
            self._client = anthropic.Anthropic(api_key=key, **options)
        return self._client

    def complete_structured(
        self, system: str, user: str, schema: type[T], *, max_tokens: int
    ) -> LLMResult[T]:
        client = self._get_client()
        tool = _tool_name(schema)
        tools = [
            {
                "name": tool,
                "description": f"Submit the {schema.__name__} result. This is the only way to answer.",
                "input_schema": schema.model_json_schema(),
            }
        ]
        tool_choice = {"type": "tool", "name": tool, "disable_parallel_tool_use": True}
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        digest = hashlib.sha256(user.encode()).hexdigest()[:12]
        input_tokens = output_tokens = 0
        model = self.model
        error: ValidationError | None = None

        for attempt in range(self._max_retries + 1):
            logger.debug(
                "llm call model=%s schema=%s attempt=%d system_chars=%d user_chars=%d user_sha=%s",
                self.model,
                schema.__name__,
                attempt,
                len(system),
                len(user),
                digest,
            )
            failure: LLMError | None = None
            silence_sdk_logging()  # re-assert before EVERY request: reconfiguration must not leak
            try:
                response = client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                )
            except Exception as exc:  # SDK errors vary; surface the type/status, never the payload
                status = getattr(exc, "status_code", None)
                failure = LLMError(
                    f"Anthropic request failed: {type(exc).__name__}"
                    + (f" (status {status})" if status else "")
                )
            if failure is not None:
                # Raised outside the ``except`` so the SDK exception (whose body may hold request
                # or response data) is neither ``__cause__`` nor ``__context__``.
                raise failure

            usage = _get(response, "usage")
            input_tokens += int(_get(usage, "input_tokens", 0) or 0)
            output_tokens += int(_get(usage, "output_tokens", 0) or 0)
            model = _get(response, "model", None) or model

            if _get(response, "stop_reason") == "max_tokens":
                # The tool input may be cut off mid-object; re-asking with the same cap would
                # truncate again, so fail now instead of spending the retry.
                logger.warning("llm reply truncated at max_tokens=%d", max_tokens)
                raise LLMOutputError(
                    "output truncated (max_tokens)",
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

            content = list(_get(response, "content", []) or [])
            block = next(
                (b for b in content if _get(b, "type") == "tool_use" and _get(b, "name") == tool),
                None,
            )
            if block is None:
                logger.warning("llm reply had no %s tool call (attempt %d)", tool, attempt)
                error = None
                messages = [
                    {
                        "role": "user",
                        "content": user
                        + "\n\nYour previous reply did not call the required tool. "
                        + f"Call {tool} with your answer.",
                    }
                ]
                continue
            try:
                value = schema.model_validate(_get(block, "input"))
            except ValidationError as exc:
                error = exc
                logger.warning(
                    "llm output failed %s validation (attempt %d, %d errors)",
                    schema.__name__,
                    attempt,
                    exc.error_count(),
                )
                messages = [
                    {"role": "user", "content": user},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": _get(block, "id"),
                                "name": tool,
                                "input": _get(block, "input"),
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": _get(block, "id"),
                                "content": _validation_feedback(exc),
                                "is_error": True,
                            }
                        ],
                    },
                ]
                continue
            return LLMResult(value, input_tokens, output_tokens, model)

        detail = f"{error.error_count()} validation errors" if error else "no tool call"
        raise LLMOutputError(
            f"model output unusable for {schema.__name__} after {self._max_retries + 1} attempts "
            f"({detail})",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
