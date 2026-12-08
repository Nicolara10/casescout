import importlib
import os
from pathlib import Path

import pytest

PACKAGES = [
    "casescout",
    "casescout.config",
    "casescout.domain",
    "casescout.sources",
    "casescout.llm",
    "casescout.ingest",
    "casescout.store",
    "casescout.retrieval",
    "casescout.graph",
    "casescout.analysis",
    "casescout.agent",
    "casescout.api",
    "casescout.evals",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports(name):
    importlib.import_module(name)


def test_version_set():
    import casescout

    assert casescout.__version__


SECRET_VARS = (
    "COURTLISTENER_API_TOKEN",
    "GOVINFO_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)


def _clear_env(monkeypatch, tmp_path):
    for var in [*SECRET_VARS, *(k for k in os.environ if k.startswith("CASESCOUT_"))]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here


def test_settings_load_without_env(monkeypatch, tmp_path):
    _clear_env(monkeypatch, tmp_path)
    from casescout.config import Settings

    s = Settings()
    assert s.anthropic_api_key is None
    assert s.llm_provider == "anthropic"
    assert s.llm_model == "claude-sonnet-5-5"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.data_dir == Path("./data")
    assert s.log_level == "INFO"


def test_empty_dotenv_secret_is_none(monkeypatch, tmp_path):
    _clear_env(monkeypatch, tmp_path)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=\nCASESCOUT_LOG_LEVEL=\n")
    from casescout.config import Settings

    s = Settings()
    assert s.anthropic_api_key is None
    assert s.log_level == "INFO"
