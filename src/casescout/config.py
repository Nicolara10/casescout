from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        env_prefix="CASESCOUT_",
        env_ignore_empty=True,
        hide_input_in_errors=True,  # Never log ValidationError.errors() with its default input.
    )

    # Secrets are unprefixed, so they need explicit aliases.
    courtlistener_api_token: SecretStr | None = Field(
        None, validation_alias=AliasChoices("COURTLISTENER_API_TOKEN")
    )
    govinfo_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("GOVINFO_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("ANTHROPIC_API_KEY")
    )
    openai_api_key: SecretStr | None = Field(None, validation_alias=AliasChoices("OPENAI_API_KEY"))

    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    # Model client limits. The SDK defaults (600 s timeout, 2 retries) would let one hung call outlive
    # the 120 s request budget, so the client gets an explicit per-request timeout and one transport
    # retry: the worst case for one model call is about 2 x llm_timeout_seconds.
    llm_timeout_seconds: float = Field(30.0, gt=0, le=120)
    llm_transport_retries: int = Field(1, ge=0, le=3)
    llm_max_tokens: int = Field(1024, ge=64, le=8192)  # per structured call (issue extraction)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = Path("./data")
    log_level: str = "INFO"

    # Local-only sources (ARCHITECTURE §1 H7, claim S; DEFAULT ON). While on, ANSWERING a question
    # makes no request to CourtListener, govinfo or any other case-law or statute source: the
    # query-time clients are cache-only (their network layer refuses to send), and statutes come
    # from the local store (``python -m casescout.ingest statutes`` fills it). It does NOT cover
    # the model provider, which still receives the description (claim M). Ingest is unaffected.
    # Combining it with remote_search_enabled or inbound_expansion_enabled is a startup error.
    # Read only in composition roots.
    local_only_sources: bool = True

    # H7 operator gate: query-time remote /search/ calls. Read only in composition roots.
    # Needs CASESCOUT_LOCAL_ONLY_SOURCES=false (the two contradict each other).
    remote_search_enabled: bool = False

    # Agent loop (Step 13). Per-request caps: exhausting one yields an answer plus a notice.
    max_iterations: int = Field(3, ge=1, le=10)
    request_llm_calls_budget: int = Field(40, ge=1)
    request_llm_input_tokens_budget: int = Field(250_000, ge=1)
    request_llm_output_tokens_budget: int = Field(20_000, ge=1)
    request_cl_calls_budget: int = Field(10, ge=0)
    request_lookup_calls_budget: int = Field(2, ge=0)
    request_wall_clock_seconds: float = Field(120.0, gt=0)
    # Paid inbound-citation enrichment during expansion (<= 3 CourtListener calls). Off by default.
    inbound_expansion_enabled: bool = False

    # API (Step 14): concurrent /research runs allowed in flight; more get an immediate 429.
    api_max_concurrent_research: int = Field(2, ge=1, le=64)

    # Step 16: ``POST /compare`` (CaseScout vs a naive RAG baseline) is NOT registered unless this
    # is set, so it is a 404 by default. A compare run costs about twice the model work.
    enable_compare: bool = False
    baseline_top_k: int = Field(10, ge=1, le=20)  # chunks the baseline retrieves (semantic only)
    baseline_max_tokens: int = Field(2048, ge=64, le=8192)  # output cap for its single call

    # CourtListener budget (free tier: 5/min, 50/hr, 125/day; Citation Lookup 60 citations/min).
    cl_per_minute: int = Field(5, ge=1)
    cl_per_hour: int = Field(50, ge=1)
    cl_per_day: int = Field(125, ge=1)
    cl_query_reserve: int = Field(25, ge=0)  # ingest stops at per_day - reserve (must stay >= 1)
    cl_lookup_per_minute: int = Field(60, ge=1)
    cl_query_max_wait: float = Field(15.0, ge=0)  # total wait allowed per query-time call

    # govinfo budget. api.govinfo.gov (api.data.gov key): hourly ceiling, 1000 default and up to
    # 36000 for a registered key. www.govinfo.gov (link service, keyless): polite per-minute cap.
    govinfo_per_hour: int = Field(1000, ge=1, le=36000)
    govinfo_www_per_minute: int = Field(60, ge=1)

    # Response size limits (uncompressed bytes) and cache quota.
    http_max_response_bytes: int = Field(1_000_000, ge=1)
    http_max_opinion_bytes: int = Field(5_000_000, ge=1)
    http_cache_max_bytes: int = Field(512 * 1024 * 1024, ge=1)

    # SQLite files for the HTTP cache and API budget; default under data_dir.
    http_cache_path: Path | None = None
    api_budget_path: Path | None = None

    # Local corpus (Step 5). The real ingest CLI defaults to bge + Chroma; "hashing" (stdlib-only,
    # lexical) and "memory" (not persisted) exist for CI, demos, and machines without [ml].
    embedder: Literal["hashing", "bge"] = "bge"
    vector_store: Literal["memory", "chroma"] = "chroma"
    metadata_db_path: Path | None = None  # default: data_dir/casescout.sqlite3
    chroma_path: Path | None = None  # default: data_dir/chroma
    hf_cache_path: Path | None = None  # default: data_dir/hf_cache (Hugging Face model weights)

    @model_validator(mode="after")
    def _check_budget(self) -> "Settings":
        if self.cl_query_reserve >= self.cl_per_day:
            raise ValueError("CASESCOUT_CL_QUERY_RESERVE must be below CASESCOUT_CL_PER_DAY")
        return self

    @model_validator(mode="after")
    def _check_local_only(self) -> "Settings":
        check_local_only(self)
        return self

    @property
    def http_cache_file(self) -> Path:
        return self.http_cache_path or self.data_dir / "http_cache.sqlite3"

    @property
    def api_budget_file(self) -> Path:
        return self.api_budget_path or self.data_dir / "api_budget.sqlite3"

    @property
    def metadata_db_file(self) -> Path:
        return self.metadata_db_path or self.data_dir / "casescout.sqlite3"

    @property
    def chroma_dir(self) -> Path:
        return self.chroma_path or self.data_dir / "chroma"

    @property
    def hf_cache_dir(self) -> Path:
        return self.hf_cache_path or self.data_dir / "hf_cache"


def check_local_only(settings: Settings) -> None:
    """Refuse to start when local-only sources is combined with a query-time source consumer.

    Loud by design: silently ignoring ``remote_search_enabled`` would leave an operator believing
    live search is on (or, worse, a ``local_only_sources`` they believe holds when it does not).
    Run by ``Settings`` validation and again at composition (``build_research_agent``), so a
    ``model_construct``-ed or mutated ``Settings`` cannot slip past."""
    if settings.local_only_sources and (
        settings.remote_search_enabled or settings.inbound_expansion_enabled
    ):
        raise ValueError(
            "CASESCOUT_LOCAL_ONLY_SOURCES (default on) forbids CASESCOUT_REMOTE_SEARCH_ENABLED and "
            "CASESCOUT_INBOUND_EXPANSION_ENABLED: answering a question may not contact any "
            "case-law or statute source. Turn the remote option off, or set "
            "CASESCOUT_LOCAL_ONLY_SOURCES=false to accept live source requests."
        )


class SettingsError(ValueError):
    """A configuration the app refuses, as ONE clean line (no pydantic dump, URL or input value)."""


def _settings_error_line(exc: ValidationError) -> str:
    # Only the message (and the field name, when there is one): never ``input``, which can hold a
    # rejected value, and never pydantic's "for further information" URL or error type.
    parts: list[str] = []
    for item in exc.errors(include_url=False, include_context=False, include_input=False):
        message = " ".join(str(item["msg"]).removeprefix("Value error, ").split())
        field = ".".join(str(p) for p in item["loc"])
        parts.append(f"{field}: {message}" if field else message)
    return "; ".join(parts) or "invalid configuration"


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        raise SettingsError(_settings_error_line(exc)) from None
