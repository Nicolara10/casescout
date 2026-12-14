"""``python -m casescout.ingest``: the ingest composition root.

The only module in ``ingest`` that imports ``casescout.config`` (ARCHITECTURE §3). It reads
Settings, builds the CourtListener client (INGEST priority), the metadata store, the embedder and
the vector store, then calls ``run_ingest``. Heavy libraries load only when ``bge`` / ``chroma``
are selected (the defaults for this real tool); ``--dry-run`` touches neither the network nor ML.

    python -m casescout.ingest --seeds my_seeds.toml --limit 20
    python -m casescout.ingest statutes --limit 200   # offline statute preload (local-only mode)
    python -m casescout.ingest reattribute            # recompute stored attribution (no network)
    CASESCOUT_EMBEDDER=hashing CASESCOUT_VECTOR_STORE=memory python -m casescout.ingest --dry-run
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from casescout.config import Settings, SettingsError, get_settings
from casescout.domain import get_courts
from casescout.ingest.pipeline import IngestReport, run_ingest
from casescout.ingest.seeds import SeedError, load_seeds, plan_queries
from casescout.sources import CourtListenerClient, IngestCapability, Priority, SourceError
from casescout.sources.factory import build_courtlistener_client, build_govinfo_client
from casescout.store import Embedder, HashingEmbedder, MetadataStore, VectorStore


def build_embedder(settings: Settings, *, offline: bool = False) -> Embedder:
    """``offline=True`` is for the QUERY-TIME/serving process (``composition``): the model must
    already be in ``hf_cache_dir`` and Hugging Face is never contacted (no download, no revision
    check). Ingest (the default) may download it: that is the provisioning step."""
    if settings.embedder == "hashing":
        return HashingEmbedder()
    from casescout.store import BgeEmbedder  # BgeEmbedder imports sentence_transformers lazily

    os.environ.setdefault("HF_HOME", str(settings.hf_cache_dir))
    return BgeEmbedder(
        settings.embedding_model, cache_dir=settings.hf_cache_dir, local_files_only=offline
    )


def build_vector_store(settings: Settings, embedder: Embedder) -> VectorStore:
    if settings.vector_store == "memory":
        from casescout.store import InMemoryVectorStore

        print(
            "warning: CASESCOUT_VECTOR_STORE=memory keeps vectors in RAM only; they are lost "
            "when this process exits (use chroma for a real corpus).",
            file=sys.stderr,
        )
        return InMemoryVectorStore()
    from casescout.store import ChromaVectorStore

    return ChromaVectorStore(settings.chroma_dir, embedder)


def build_client(settings: Settings) -> CourtListenerClient:
    return build_courtlistener_client(settings, priority=Priority.INGEST)


def run_statutes_command(argv: Sequence[str]) -> int:
    """``python -m casescout.ingest statutes``: the offline statute preload (INGEST: it calls
    govinfo, so it is the one place statute text enters; query time then reads the store)."""
    from casescout.ingest.statutes import DEFAULT_LIMIT, run_statute_preload

    parser = argparse.ArgumentParser(
        prog="python -m casescout.ingest statutes",
        description="Store the federal statute text the corpus cites (for local-only sources).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"fetch at most this many statutes per run (default {DEFAULT_LIMIT})",
    )
    args = parser.parse_args(list(argv))
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    logging.basicConfig(level=logging.WARNING)
    try:
        settings = get_settings()
        logging.getLogger("casescout").setLevel(settings.log_level.upper())
        client = build_govinfo_client(settings, priority=Priority.INGEST)  # network ON: ingest
        try:
            with MetadataStore(settings.metadata_db_file) as store:
                report = run_statute_preload(store, client, limit=args.limit)
        finally:
            client.close()
    except (SettingsError, SourceError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report.summary())
    if report.limit_reached:
        print("stopped: --limit reached; re-run to continue.")
    for message in report.errors:
        print(f"error: {message}", file=sys.stderr)
    return 1 if report.errors else 0


def _reattribute_vectors(settings: Settings) -> VectorStore | None:
    """The vector store whose ``attributable`` metadata reattribution should refresh, or ``None``.

    Reattribution recomputes spans from STORED text; it needs no embedder. The embedder (and the
    ``[ml]`` extra) are needed only to open a persisted Chroma collection, so they are built here,
    lazily, and only when a persisted collection exists. A memory store holds nothing to refresh, a
    machine that never ingested has no collection, and a machine without ``[ml]`` cannot open one;
    in each case this is skipped. That is safe: that metadata is advisory, and every read goes
    through ``eligible_spans`` (a stale flag cannot surface text)."""
    if settings.vector_store != "chroma" or not settings.chroma_dir.exists():
        return None
    try:
        return build_vector_store(settings, build_embedder(settings, offline=True))
    except (ImportError, RuntimeError, OSError) as exc:
        print(
            f"note: vector metadata not refreshed ({exc}); stored attribution is updated and "
            "reads are gated by it. Re-run with the [ml] extra to refresh it.",
            file=sys.stderr,
        )
        return None


def run_reattribute_command(argv: Sequence[str]) -> int:
    """``python -m casescout.ingest reattribute``: recompute stored attribution (NO network)."""
    from casescout.ingest.reattribute import run_reattribute

    parser = argparse.ArgumentParser(
        prog="python -m casescout.ingest reattribute",
        description=(
            "Recompute every stored opinion's attributable spans under the current attribution "
            "version, from the stored text (no network, no re-embedding), and clear the affected "
            "stance-cache entries."
        ),
    )
    parser.add_argument(
        "--skip-vectors",
        action="store_true",
        help="do not update the vector store's attributable metadata (advisory; reads are gated)",
    )
    args = parser.parse_args(list(argv))
    logging.basicConfig(level=logging.WARNING)
    try:
        settings = get_settings()
        logging.getLogger("casescout").setLevel(settings.log_level.upper())
        vectors = None if args.skip_vectors else _reattribute_vectors(settings)
        with MetadataStore(settings.metadata_db_file) as store:
            report = run_reattribute(store, vectors)
    except (SettingsError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report.summary())
    return 0


def _print_plan(seeds_path: Path | None) -> int:
    seeds = load_seeds(seeds_path)
    registry = get_courts()
    total_calls = 0
    for seed in seeds:
        for plan in plan_queries(seed):
            courts = ",".join(plan.courts)
            cutoff = f" filed_before={plan.filed_before}" if plan.filed_before else ""
            print(f"[{courts}]{cutoff} pages<={seed.max_pages}  {seed.query}")
            total_calls += seed.max_pages
    print(
        f"{len(seeds)} seed(s), up to {total_calls} search call(s) plus ~1 opinion fetch per "
        f"writing; courts in scope: {', '.join(sorted(registry))}"
    )
    return 0


def _print_report(report: IngestReport) -> None:
    print(report.summary())
    if report.budget_exhausted:
        print("stopped: API budget exhausted; re-run later to resume.")
    if report.limit_reached:
        print("stopped: --limit reached; re-run to continue.")
    for message in report.errors:
        print(f"error: {message}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "statutes":
        return run_statutes_command(raw[1:])
    if raw and raw[0] == "reattribute":
        return run_reattribute_command(raw[1:])
    parser = argparse.ArgumentParser(prog="python -m casescout.ingest", description=__doc__)
    parser.add_argument("--seeds", type=Path, help="seeds TOML (default: the packaged starter)")
    parser.add_argument("--limit", type=int, help="stop after ingesting this many clusters")
    parser.add_argument(
        "--reembed",
        action="store_true",
        help="ingest queued clusters again for the selected model and vector store",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the search plan and exit")
    args = parser.parse_args(raw)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    logging.basicConfig(level=logging.WARNING)
    try:
        if args.dry_run:
            return _print_plan(args.seeds)
        seeds = load_seeds(args.seeds)
        settings = get_settings()
        logging.getLogger("casescout").setLevel(settings.log_level.upper())
        embedder = build_embedder(settings)
        vectors = build_vector_store(settings, embedder)
        client = build_client(settings)
        try:
            with MetadataStore(settings.metadata_db_file) as store:
                report = run_ingest(
                    seeds,
                    client=client,
                    store=store,
                    embedder=embedder,
                    vectors=vectors,
                    capability=IngestCapability.issue(),
                    limit=args.limit,
                    reembed=args.reembed,
                )
        finally:
            client.close()
    except (SettingsError, SeedError, SourceError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_report(report)
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
