"""A small stored corpus with known reporter citations, for the graph tests (no network)."""

from __future__ import annotations

from casescout.store import MetadataStore
from ingest_helpers import make_case, make_opinion, verified

# cluster -> (own citation, opinions {opinion_id: text})
CORPUS = {
    1: (
        ("100", "F.3d", "200"),
        {
            10: "As held in Beta v. Gamma, 200 So.2d 300 (Fla. 1970), and in Delta v. Eps, "
            "5 U.S. 7 (1803). We follow Self v. Self, 100 F.3d 200. But see Nobody v. Else, "
            "999 F.3d 1 (11th Cir. 1999). Id. at 5."
        },
    ),
    2: (("200", "So. 2d", "300"), {20: "See Alpha v. Beta, 100 F.3d 200, 205; 5 U.S. 7, 9."}),
    3: (("5", "U.S.", "7"), {30: "Marbury concerns no reporter citation we hold."}),
    4: (
        ("7", "F. Supp. 2d", "8"),
        {40: "A majority with no citations.", 41: "Dissent: see 100 F.3d 200 and 100 S.Ct. 1."},
    ),
}


def seed_corpus(store: MetadataStore) -> None:
    for cluster_id, (key, opinions) in CORPUS.items():
        store.upsert_case(
            make_case(
                cluster_id,
                opinion_ids=list(opinions),
                citations=[verified(*key, cluster_id)],
            )
        )
        for opinion_id, text in opinions.items():
            store.upsert_opinion(make_opinion(opinion_id, cluster_id, text))
