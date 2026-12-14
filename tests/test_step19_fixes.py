"""Step 19 review fixes: lazy reattribute, one-line settings errors, launcher host normalization."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
import uvicorn

from casescout import serve
from casescout.config import Settings, SettingsError, get_settings
from casescout.evals.suite import load_suite
from casescout.evals.world import seed_case
from casescout.ingest import __main__ as ingest_cli
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore

ROOT = Path(__file__).resolve().parents[1]
CONFLICT = {"CASESCOUT_REMOTE_SEARCH_ENABLED": "true"}  # contradicts the local-only default


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """No .env, no cached settings, a private data dir; the real defaults (bge + chroma)."""
    monkeypatch.chdir(tmp_path)
    for key in (
        "CASESCOUT_EMBEDDER",
        "CASESCOUT_VECTOR_STORE",
        "CASESCOUT_LOCAL_ONLY_SOURCES",
        "CASESCOUT_REMOTE_SEARCH_ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CASESCOUT_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _seed(db: Path) -> None:
    suite = load_suite(ROOT / "suites" / "core.toml")
    with MetadataStore(db) as store:
        seed_case(store, InMemoryVectorStore(), HashingEmbedder(), suite.corpus[0])


# -- D1: reattribute needs no embedder / [ml] unless a persisted collection exists -----------------


def _no_embedder(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("reattribute built an embedder it does not need")

    monkeypatch.setattr(ingest_cli, "build_embedder", boom)
    monkeypatch.setattr(ingest_cli, "build_vector_store", boom)


def test_reattribute_runs_on_a_plain_dev_install_with_the_real_defaults(
    clean_env, monkeypatch, capsys
):
    settings = get_settings()
    assert settings.embedder == "bge" and settings.vector_store == "chroma"  # no hashing override
    _seed(settings.metadata_db_file)
    _no_embedder(monkeypatch)  # no chroma dir exists: nothing to refresh, nothing to build
    assert ingest_cli.main(["reattribute"]) == 0
    out = capsys.readouterr().out
    assert "opinions=" in out and "opinions=0" not in out


def test_reattribute_with_skip_vectors_never_builds_an_embedder(clean_env, monkeypatch):
    settings = get_settings()
    _seed(settings.metadata_db_file)
    settings.chroma_dir.mkdir(parents=True)  # even with a persisted collection present
    _no_embedder(monkeypatch)
    assert ingest_cli.main(["reattribute", "--skip-vectors"]) == 0


def test_reattribute_with_the_memory_store_builds_nothing(clean_env, monkeypatch):
    monkeypatch.setenv("CASESCOUT_VECTOR_STORE", "memory")
    get_settings.cache_clear()
    _seed(get_settings().metadata_db_file)
    _no_embedder(monkeypatch)
    assert ingest_cli.main(["reattribute"]) == 0


def test_reattribute_degrades_when_a_persisted_collection_cannot_be_opened(
    clean_env, monkeypatch, capsys
):
    """A chroma dir exists but the [ml] extra is missing: attribution still updates, with a note."""
    settings = get_settings()
    _seed(settings.metadata_db_file)
    settings.chroma_dir.mkdir(parents=True)

    def no_ml(*_a, **_k):
        raise RuntimeError("BgeEmbedder needs the [ml] extra")

    monkeypatch.setattr(ingest_cli, "build_embedder", no_ml)
    assert ingest_cli.main(["reattribute"]) == 0
    captured = capsys.readouterr()
    assert "opinions=" in captured.out
    assert captured.err.startswith("note: vector metadata not refreshed")


def test_reattribute_still_refreshes_vectors_when_they_can_be_opened(clean_env, monkeypatch):
    settings = get_settings()
    _seed(settings.metadata_db_file)
    settings.chroma_dir.mkdir(parents=True)
    store = InMemoryVectorStore()
    seen: list[str] = []
    monkeypatch.setattr(ingest_cli, "build_embedder", lambda *_a, **_k: HashingEmbedder())
    monkeypatch.setattr(ingest_cli, "build_vector_store", lambda *_a, **_k: store)
    monkeypatch.setattr(store, "update_attributable", lambda flags: seen.extend(flags))
    assert ingest_cli.main(["reattribute"]) == 0
    assert seen  # the vector metadata was refreshed


# -- D2: a refused configuration is ONE clean line ----------------------------------------------


def _assert_one_clean_line(text: str) -> None:
    lines = text.strip().splitlines()
    assert len(lines) == 1, text
    assert lines[0].startswith("error: ") and "CASESCOUT_LOCAL_ONLY_SOURCES" in lines[0]
    for noise in ("validation error", "pydantic", "https://", "Traceback", "[type=", "input"):
        assert noise not in text, noise


def test_get_settings_raises_a_one_line_settings_error(clean_env, monkeypatch):
    monkeypatch.setenv("CASESCOUT_REMOTE_SEARCH_ENABLED", "true")
    with pytest.raises(SettingsError) as err:
        get_settings()
    assert "\n" not in str(err.value) and "pydantic" not in str(err.value)
    assert err.value.__cause__ is None and err.value.__suppress_context__


@pytest.mark.parametrize(
    "argv",
    [
        ["serve"],
        ["ingest"],
        ["ingest", "statutes"],
        ["ingest", "reattribute"],
        ["graph"],
        ["evals"],
    ],
)
def test_every_entrypoint_prints_one_clean_line_for_the_conflict(
    clean_env, monkeypatch, capsys, argv
):
    monkeypatch.setenv("CASESCOUT_REMOTE_SEARCH_ENABLED", "true")
    get_settings.cache_clear()
    import casescout.evals.__main__ as evals_cli
    import casescout.graph.__main__ as graph_cli

    entry = {
        "serve": lambda: serve.main([]),
        "ingest": lambda: ingest_cli.main(argv[1:]),
        "graph": lambda: graph_cli.main([]),
        "evals": lambda: evals_cli.main([]),
    }[argv[0]]
    assert entry() == 2
    _assert_one_clean_line(capsys.readouterr().err)


def test_a_malformed_setting_value_is_also_one_line_without_the_rejected_value(
    clean_env, monkeypatch
):
    monkeypatch.setenv("CASESCOUT_MAX_ITERATIONS", "SECRET-VALUE-999")
    with pytest.raises(SettingsError) as err:
        get_settings()
    text = str(err.value)
    assert "\n" not in text and "SECRET-VALUE-999" not in text
    assert text.startswith("max_iterations: ")


# -- launcher: no name resolution, brackets removed ----------------------------------------------


def test_bind_address_normalizes_localhost_and_ipv6_brackets():
    assert serve.bind_address("localhost") == "127.0.0.1"
    assert serve.bind_address("LOCALHOST") == "127.0.0.1"
    assert serve.bind_address("[::1]") == "::1"
    assert serve.bind_address("127.0.0.1") == "127.0.0.1"
    assert serve.bind_address("::1") == "::1"


@pytest.mark.parametrize(
    ("given", "bound"), [("localhost", "127.0.0.1"), ("[::1]", "::1"), ("127.0.0.2", "127.0.0.2")]
)
def test_main_hands_uvicorn_the_normalized_host_and_never_resolves(
    monkeypatch, tmp_path, given, bound
):
    seen: list[uvicorn.Config] = []

    class StubServer:
        def __init__(self, config: uvicorn.Config) -> None:
            seen.append(config)

        def run(self) -> None:
            pass

    def no_dns(*_a, **_k):
        raise AssertionError("the launcher resolved a host name")

    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    monkeypatch.setattr(socket, "gethostbyname", no_dns)
    monkeypatch.setattr(serve, "get_settings", lambda: Settings(_env_file=None, data_dir=tmp_path))
    monkeypatch.setattr(serve.uvicorn, "Server", StubServer)
    assert serve.main(["--host", given]) == 0
    assert seen[0].host == bound


def test_the_ipv6_loopback_reaches_the_server_config_without_brackets():
    config = serve.build_server_config(object(), serve.bind_address("[::1]"), 0)
    assert config.host == "::1"
