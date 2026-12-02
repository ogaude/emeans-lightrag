"""Facts behind "compare names, not stored vectors" and "thresholds do not transfer".

- Share of the candidate pairs of a stored-vector plan whose two entities have
  the same description in the graph.
- Median and 99th-percentile cosine of random entity-name pairs, per name cache.

    python benchmarks/name_vs_stored_stats.py --graph benchmarks/data/rag_mix/graph_chunk_entity_relation.graphml \
        --stored-plan benchmarks/results/plans/plan_mix_0.88.json.gz \
        --cache bge-m3=benchmarks/out/mix_names.npz --cache embeddinggemma-2=benchmarks/out/mix_names_gemma.npz \
        --out benchmarks/results/name_vs_stored_stats.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import networkx as nx
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--stored-plan", required=True)
    ap.add_argument("--cache", action="append", default=[], help="label=path.npz")
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    g = nx.read_graphml(args.graph)
    opener = gzip.open if args.stored_plan.endswith(".gz") else open
    with opener(args.stored_plan, "rt") as fh:
        plan = json.load(fh)
    pairs = [(a, b) for grp in plan["groups"] for a, b, _ in grp["pairs"]]

    def desc(n):
        return str(g.nodes[n].get("description", "")).strip().lower()

    same = sum(desc(a) == desc(b) for a, b in pairs)
    out = {
        "stored_plan": args.stored_plan,
        "threshold": plan["config"]["threshold"],
        "pairs": len(pairs),
        "pairs_with_identical_description": same,
        "share": same / len(pairs),
        "random_name_pairs": {},
    }
    rng = np.random.default_rng(0)
    for spec in args.cache:
        label, path = spec.split("=", 1)
        with np.load(path) as d:
            v = d["vectors"].astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        i, j = rng.integers(0, len(v), args.pairs), rng.integers(0, len(v), args.pairs)
        s = (v[i] * v[j]).sum(1)
        out["random_name_pairs"][label] = {
            "n": args.pairs,
            "median": float(np.median(s)),
            "p99": float(np.percentile(s, 99)),
        }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
