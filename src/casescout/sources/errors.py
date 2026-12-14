"""Error types for the external-source layer (ARCHITECTURE §10.2)."""

from __future__ import annotations

from datetime import datetime


class SourceError(Exception):
    """Base class for every failure raised by ``casescout.sources``."""

    # Which request failed (set by the gateway for HTTP failures): the *final* hop, so a redirect
    # chain's destination is distinguishable from its first request.
    hop_host: str | None = None
    hop_path: str | None = None

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class DisallowedRequest(SourceError):
    """The request is not on the read-only allowlist (H2). Raised before any network I/O."""


class EgressDisabled(SourceError):
    """Local-only sources mode: this client may read its cache but never send a request.

    Raised after the allowlist check and the cache read, before any budget or I/O. It is a
    ``SourceError`` so every existing degradation path (notice, "not retrieved") handles it; it is
    never retried and never papered over by a fallback endpoint.
    """


class MissingTokenError(SourceError):
    """A CourtListener call was attempted without ``COURTLISTENER_API_TOKEN``."""


class MissingApiKeyError(SourceError):
    """A govinfo API call (the fallback path) was attempted without ``GOVINFO_API_KEY``."""


class InvalidApiKeyError(SourceError):
    """The configured govinfo key is not shaped like an api.data.gov key. Never includes the value."""


class DiscoveryInconclusive(SourceError):
    """A lookup could not be completed, so absence is *not* established (degrade, do not say 404)."""


class InvalidTokenError(SourceError):
    """The configured token is not shaped like a CourtListener token. Never includes the value."""


class NotFound(SourceError):
    """The remote resource does not exist (HTTP 404)."""


class BudgetExhausted(SourceError):
    """No API budget is available (local windows or a server-side 429).

    ``retry_after`` (seconds) and ``wait_until`` (UTC) say when a retry could succeed, when known.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        wait_until: datetime | None = None,
        window: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after
        self.wait_until = wait_until
        self.window = window
