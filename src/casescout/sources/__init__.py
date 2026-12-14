"""External data sources: allowlisted HTTP, cache, budget, CourtListener client."""

from casescout.sources.allowlist import AllowlistTransport
from casescout.sources.budget import ApiBudget, BudgetLimits, Priority
from casescout.sources.cache import HttpCache
from casescout.sources.courtlistener import CourtListenerClient
from casescout.sources.errors import (
    BudgetExhausted,
    DisallowedRequest,
    DiscoveryInconclusive,
    EgressDisabled,
    InvalidApiKeyError,
    InvalidTokenError,
    MissingApiKeyError,
    MissingTokenError,
    NotFound,
    SourceError,
)
from casescout.sources.govinfo import GovinfoClient
from casescout.sources.http import HttpGateway
from casescout.sources.remote_query import (
    IngestCapability,
    InvalidRemoteQuery,
    RemoteQuery,
    UnknownTermError,
)

__all__ = [
    "AllowlistTransport",
    "ApiBudget",
    "BudgetExhausted",
    "BudgetLimits",
    "CourtListenerClient",
    "DisallowedRequest",
    "DiscoveryInconclusive",
    "EgressDisabled",
    "GovinfoClient",
    "HttpCache",
    "HttpGateway",
    "IngestCapability",
    "InvalidApiKeyError",
    "InvalidRemoteQuery",
    "InvalidTokenError",
    "MissingApiKeyError",
    "MissingTokenError",
    "NotFound",
    "Priority",
    "RemoteQuery",
    "SourceError",
    "UnknownTermError",
]
