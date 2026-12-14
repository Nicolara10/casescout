"""``python -m casescout.ingest``: wiring only (no network, no ML libraries)."""

from __future__ import annotations

import pytest

from casescout.config import Settings
from casescout.ingest import __main__ as cli
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from ingest_helpers import FakeCourtListener, make_hit, opinion_dto, paragraphs


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in (
        "CASESCOUT_EMBEDDER",
        "CASESCOUT_VECTOR_STORE",
        "COURTLISTENER_API_TOKEN",
        "CASESCOUT_METADATA_DB_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CASESCOUT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)  # no stray .env
    cli.get_settings.cache_clear()
    yield
    cli.get_settings.cache_clear()


def test_settings_defaults_select_the_real_stack(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert (s.embedder, s.vector_store) == ("bge", "chroma")
    assert s.metadata_db_file == tmp_path / "casescout.sqlite3"
    assert s.chroma_dir == tmp_path / "chroma" and s.hf_cache_dir == tmp_path / "hf_cache"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    custom = Settings(data_dir=tmp_path, chroma_path=tmp_path / "c", embedder="hashing")
    assert custom.chroma_dir == tmp_path / "c" and custom.embedder == "hashing"
    with pytest.raises(ValueError):
        Settings(embedder="gpt")


def test_dry_run_prints_the_plan_without_network_or_ml(capsys):
    assert cli.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[ca5] filed_before=1981-09-30" in out and "search call(s)" in out


def test_dry_run_with_a_custom_seed_file(tmp_path, capsys):
    path = tmp_path / "s.toml"
    path.write_text('[court_groups]\nx = ["fla"]\n[[seeds]]\nquery = "tort"\ngroups = ["x"]\n')
    assert cli.main(["--dry-run", "--seeds", str(path)]) == 0
    out = capsys.readouterr().out
    assert "[fla]" in out and "tort" in out and "1 seed(s)" in out


def test_bad_arguments_and_seed_files(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--limit", "0"])
    bad = tmp_path / "bad.toml"
    bad.write_text("nope = [")
    assert cli.main(["--seeds", str(bad), "--dry-run"]) == 2
    assert "error:" in capsys.readouterr().err


def test_embedder_and_vector_store_are_switchable():
    assert isinstance(cli.build_embedder(Settings(embedder="hashing")), HashingEmbedder)
    s = Settings(embedder="hashing", vector_store="memory")
    assert isinstance(cli.build_vector_store(s, HashingEmbedder()), InMemoryVectorStore)


def test_full_run_through_main_with_a_fake_client(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CASESCOUT_EMBEDDER", "hashing")
    monkeypatch.setenv("CASESCOUT_VECTOR_STORE", "memory")
    fake = FakeCourtListener(
        [make_hit(10, opinion_ids=(100,), name="A v. B")],
        {100: opinion_dto(100, 10, paragraphs("Some opinion text about negligence."))},
    )
    fake.close = lambda: None
    monkeypatch.setattr(cli, "build_client", lambda settings: fake)
    assert cli.main(["--limit", "5"]) == 0
    out = capsys.readouterr()
    assert "clusters=1" in out.out and "memory" in out.err  # warns vectors are not persisted
    with MetadataStore(tmp_path / "data" / "casescout.sqlite3") as store:
        assert store.get_case(10) is not None and store.count_chunks() == 1


def test_missing_token_is_a_clean_error(monkeypatch, capsys):
    # real client, no token: the first request fails with a clear message, no traceback
    monkeypatch.setenv("CASESCOUT_EMBEDDER", "hashing")
    monkeypatch.setenv("CASESCOUT_VECTOR_STORE", "memory")
    assert cli.main([]) == 2
    assert "COURTLISTENER_API_TOKEN" in capsys.readouterr().err


def test_reembed_flag_is_passed_to_run_ingest(monkeypatch):
    monkeypatch.setenv("CASESCOUT_EMBEDDER", "hashing")
    monkeypatch.setenv("CASESCOUT_VECTOR_STORE", "memory")
    seen = {}

    def fake_run(seeds, **kwargs):
        seen.update(kwargs)
        return cli.IngestReport()

    fake = FakeCourtListener([], {})
    fake.close = lambda: None
    monkeypatch.setattr(cli, "build_client", lambda settings: fake)
    monkeypatch.setattr(cli, "run_ingest", fake_run)
    assert cli.main([]) == 0 and seen["reembed"] is False
    assert cli.main(["--reembed"]) == 0 and seen["reembed"] is True


def test_the_serving_embedder_is_built_offline_and_the_ingest_embedder_may_download(
    monkeypatch, tmp_path
):
    """FIX 5: composition (the serving process) must not be able to reach Hugging Face; ingest keeps
    the ability to provision the model."""
    import casescout.store as store_module
    from casescout.composition import build_research_agent
    from casescout.llm import FakeProvider

    made = []

    class Spy:
        def __init__(self, hf_name, *, cache_dir=None, batch_size=32, local_files_only=False):
            made.append(local_files_only)
            self.local_files_only = local_files_only

    monkeypatch.setattr(store_module, "BgeEmbedder", Spy)
    s = Settings(_env_file=None, embedder="bge", data_dir=tmp_path)
    assert cli.build_embedder(s).local_files_only is False  # ingest: may download
    assert cli.build_embedder(s, offline=True).local_files_only is True
    assert made == [False, True]

    made.clear()
    monkeypatch.setattr(
        "casescout.composition.build_vector_store", lambda settings, embedder: InMemoryVectorStore()
    )
    runtime = build_research_agent(
        Settings(_env_file=None, embedder="bge", data_dir=tmp_path / "d", llm_provider="fake"),
        provider=FakeProvider(),
    )
    assert made == [True]  # the production composition root asks for the offline embedder
    assert isinstance(runtime.embedder, Spy) and runtime.embedder.local_files_only is True
    runtime.close()


def test_the_bge_embedder_sets_hugging_face_offline_when_asked(monkeypatch):
    """The real class (``sentence_transformers`` faked: [ml] is not installed in CI)."""
    import sys
    import types

    seen = {}

    class ST:
        def __init__(self, name, **kwargs):
            seen.update(kwargs)
            seen["offline_env"] = (
                __import__("os").environ.get("HF_HUB_OFFLINE"),
                __import__("os").environ.get("TRANSFORMERS_OFFLINE"),
            )

        def get_embedding_dimension(self):
            return 384

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=ST)
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    from casescout.store import BgeEmbedder

    BgeEmbedder(local_files_only=True)
    assert seen["local_files_only"] is True and seen["offline_env"] == ("1", "1")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE")
    seen.clear()
    BgeEmbedder()  # ingest/provisioning: online
    assert seen["local_files_only"] is False and seen["offline_env"] == (None, None)
