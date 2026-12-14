"""``python -m casescout.graph``: the graph composition root.

The only module in ``graph`` that imports ``casescout.config`` (ARCHITECTURE §3). Builds the free
local edges from the stored opinions (no network). Paid inbound enrichment runs only when asked:

    python -m casescout.graph
    python -m casescout.graph --inbound 12345 67890 --cap 10
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from casescout.config import SettingsError, get_settings
from casescout.graph.builder import EdgeBuildReport, build_inbound_edges, build_local_edges
from casescout.graph.graph import CitationGraph
from casescout.sources import Priority, SourceError
from casescout.sources.factory import build_courtlistener_client
from casescout.store import MetadataStore


def _print_report(label: str, report: EdgeBuildReport) -> None:
    print(f"{label}: {report.summary()}")
    if report.budget_exhausted:
        print("stopped: API budget exhausted; re-run later to resume.")
    if report.cap_reached:
        print("stopped: --cap reached; re-run to continue.")
    for message in report.errors:
        print(f"error: {message}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m casescout.graph", description=__doc__)
    parser.add_argument(
        "--inbound",
        nargs="+",
        type=int,
        metavar="CLUSTER_ID",
        help="also fetch who cites these anchor cases (PAID: uses the API budget)",
    )
    parser.add_argument(
        "--cap", type=int, default=5, help="max API pages for --inbound (default: 5)"
    )
    args = parser.parse_args(argv)
    if args.cap < 1:
        parser.error("--cap must be at least 1")

    logging.basicConfig(level=logging.WARNING)
    try:
        settings = get_settings()
        logging.getLogger("casescout").setLevel(settings.log_level.upper())
        with MetadataStore(settings.metadata_db_file) as store:
            _print_report("local", build_local_edges(store))
            failed = False
            if args.inbound:
                client = build_courtlistener_client(settings, priority=Priority.INGEST)
                try:
                    report = build_inbound_edges(store, client, anchors=args.inbound, cap=args.cap)
                finally:
                    client.close()
                _print_report("inbound", report)
                failed = bool(report.errors)
            graph = CitationGraph.from_store(store)
            print(f"graph: {len(graph)} case(s), {graph.edge_count} cites edge(s)")
    except (SettingsError, SourceError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
