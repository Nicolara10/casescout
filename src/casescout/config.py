from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_prefix="CASESCOUT_", env_ignore_empty=True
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
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = Path("./data")
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
