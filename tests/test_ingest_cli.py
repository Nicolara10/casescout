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
