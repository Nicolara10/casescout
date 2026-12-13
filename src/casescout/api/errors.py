"""RFC 7807 problem responses and the exception -> problem mapping (ARCHITECTURE §10.2).

A problem body is built ONLY from fixed strings, the error class and the request id. It never
contains the exception message (which could quote the user's text, model output, URLs or a key),
a traceback, or any user input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi.responses import JSONResponse

from casescout.llm import LLMError, LLMOutputError
from casescout.retrieval import FilterViolation
from casescout.sources.errors import (
    BudgetExhausted,
    DisallowedRequest,
    NotFound,
    SourceError,
)

PROBLEM_MEDIA_TYPE = "application/problem+json"
TYPE_PREFIX = "urn:casescout:problem:"


@dataclass(frozen=True, slots=True)
class ProblemSpec:
    status: int
    code: str
    title: str
    detail: str


class ApiProblem(Exception):
    """Raised inside request handling; rendered by the app's exception handler."""

    def __init__(
        self,
        spec: ProblemSpec,
        *,
        headers: dict[str, str] | None = None,
        fields: list[str] | None = None,
    ) -> None:
        super().__init__(spec.code)
        self.spec = spec
        self.headers = headers or {}
        self.fields = fields


INVALID_REQUEST = ProblemSpec(
    422, "invalid_request", "Invalid request", "The request body failed validation."
)
BODY_TOO_LARGE = ProblemSpec(
    413, "body_too_large", "Request body too large", "The request body exceeds the size limit."
)
TOO_MANY_REQUESTS = ProblemSpec(
    429,
    "too_many_requests",
    "Too many requests",
    "Too many research requests are running; retry shortly.",
)
INTERNAL = ProblemSpec(
    500, "internal_error", "Internal error", "The request could not be completed."
)

# Most specific first: the first isinstance match wins.
_MAPPING: tuple[tuple[type[BaseException], ProblemSpec], ...] = (
    (
        BudgetExhausted,
        ProblemSpec(
            503,
            "budget_exhausted",
            "Upstream budget exhausted",
            "An upstream API budget is exhausted; try again later.",
        ),
    ),
    (
        NotFound,
        ProblemSpec(
            502,
            "source_not_found",
            "Upstream resource not found",
            "An upstream source had no such record.",
        ),
    ),
    (
        DisallowedRequest,
        ProblemSpec(
            500,
            "disallowed_request",
            "Request refused",
            "An outbound request was refused by policy.",
        ),
    ),
    (
        SourceError,
        ProblemSpec(
            502, "source_error", "Upstream source error", "An upstream legal source failed."
        ),
    ),
    (
        LLMOutputError,
        ProblemSpec(
            502,
            "llm_output_invalid",
            "Model output invalid",
            "The model returned output that failed validation.",
        ),
    ),
    (
        LLMError,
        ProblemSpec(502, "llm_error", "Model error", "The language model call failed."),
    ),
    (
        FilterViolation,
        ProblemSpec(
            500,
            "filter_violation",
            "Result filter violation",
            "A result violated the hard search filters and was withheld.",
        ),
    ),
)


def spec_for(exc: BaseException) -> ProblemSpec:
    for cls, spec in _MAPPING:
        if isinstance(exc, cls):
            return spec
    return INTERNAL


def problem_for(exc: BaseException) -> ApiProblem:
    headers: dict[str, str] = {}
    if isinstance(exc, BudgetExhausted) and exc.retry_after is not None and exc.retry_after >= 0:
        headers["Retry-After"] = str(int(exc.retry_after) + 1)
    return ApiProblem(spec_for(exc), headers=headers)


def problem_response(
    spec: ProblemSpec,
    request_id: str,
    *,
    headers: dict[str, str] | None = None,
    fields: list[str] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "type": TYPE_PREFIX + spec.code,
        "title": spec.title,
        "status": spec.status,
        "detail": spec.detail,
        "code": spec.code,
        "request_id": request_id,
    }
    if fields is not None:
        body["fields"] = fields
    return JSONResponse(
        body, status_code=spec.status, media_type=PROBLEM_MEDIA_TYPE, headers=headers
    )
