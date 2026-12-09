"""Real-graph blocking recall over seeds: faiss's NumpyEmeans called directly (as before emeans-core)
against ``emeans_core.fit`` (through this package's ``cluster``), on the same normalised rows and
neighbor rule, and what moved seed 1234.

Bge-m3 entity names from the name cache, entity types from the graph, threshold 0.90, the
defaults (k = n / 10, 3 epochs, the row's own cluster plus its 2 nearest others). Counts the
true pairs (exhaustive search, same type) that the blocking cannot reach. Seed 1234 is also run
with the two neighbor rules, both label kinds and both normalisations, to find which change moves it.
CPU only, no embedding calls.

    python benchmarks/recall_seeds.py --out benchmarks/results/recall_seeds_core025.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import emeans_core
import faiss
import networkx as nx
import numpy as np
from faiss.contrib.e_means import NumpyEmeans

from emeans_lightrag._backend import cluster
from emeans_lightrag.entity_dedup import DedupConfig, exhaustive_pairs

ROOT = Path(__file__).parent


def nearest(x: np.ndarray, centroids: np.ndarray, m: int) -> np.ndarray:
    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    return index.search(np.ascontiguousarray(x), m)[1].astype(np.int64)


def visits(x: np.ndarray, labels: np.ndarray, centroids: np.ndarray, rule: str) -> np.ndarray:
    """Clusters each row is compared in besides its own: "old" = its 3 nearest, "new" = its 2 nearest others."""
    near = nearest(x, centroids, 3)
    if rule == "old":
        return near
    other = near != labels[:, None]
    picked = np.take_along_axis(near, np.argsort(~other, axis=1, kind="stable")[:, :2], axis=1)
    return np.where(np.arange(2)[None, :] < other.sum(axis=1)[:, None], picked, labels[:, None])


def missed(truth, names, x, labels, centroids, rule="new") -> list[str]:
    probes = visits(x, labels, centroids, rule)
    seen = [set(map(int, probes[i])) | {int(labels[i])} for i in range(len(labels))]
    return [
        f"{names[i]} ~ {names[j]} ({s:.3f})"
        for i, j, s in truth
        if labels[j] not in seen[i] and labels[i] not in seen[j]
    ]


def faiss_fit(x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    em = NumpyEmeans(x.shape[1], k, nepochs=3, seed=seed, spherical=True)
    centroids, labels = em.train(x)
    if labels is None:
        labels = em.assign(x)
    return np.asarray(labels).reshape(-1).astype(np.int64), np.asarray(centroids, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "out" / "mix_names.npz"))
    ap.add_argument("--graph", default=str(ROOT / "data" / "rag_mix" / "graph_chunk_entity_relation.graphml"))
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out")
    args = ap.parse_args()

    cache = np.load(args.cache, allow_pickle=True)
    names, v = [str(n) for n in cache["names"]], cache["vectors"].astype(np.float32)
    graph = nx.read_graphml(args.graph)
    types = [str(graph.nodes[n].get("entity_type", "")) for n in names]
    truth = exhaustive_pairs(v, types, args.threshold)
    n = len(names)
    k = DedupConfig().resolve_k(n)  # the default k = n / cluster_size, as the CLI computes it
    x = emeans_core.l2_normalize(v)
    print(
        f"{n} names, k {k}, threshold {args.threshold}, true pairs {len(truth)}, emeans-core {emeans_core.__version__}"
    )

    rows = []
    for seed in range(1, args.seeds + 1):
        labels, centroids = faiss_fit(x, k, seed)
        res = cluster(x, k, backend="cpu", seed=seed, nepochs=3, normalized=True)
        row = {
            "seed": seed,
            "faiss_numpy_emeans": len(missed(truth, names, x, labels, centroids)),
            "emeans_core_fit": len(missed(truth, names, x, res.labels, res.centroids)),
        }
        rows.append(row)
        print(
            f"seed {seed:2d}  missed: faiss NumpyEmeans {row['faiss_numpy_emeans']}"
            f"  emeans_core.fit {row['emeans_core_fit']}"
        )
    old = [r["faiss_numpy_emeans"] for r in rows]
    new = [r["emeans_core_fit"] for r in rows]
    same = sum(a == b for a, b in zip(old, new, strict=True))
    print(
        f"mean missed of {len(truth)}: faiss NumpyEmeans {np.mean(old):.2f}, emeans_core.fit {np.mean(new):.2f}; "
        f"equal on {same} of {len(rows)} seeds"
    )

    # Seed 1234 (the default): which change moves it.
    by_norm = {
        "x / norm (2026-12-02 code)": np.ascontiguousarray(v / np.linalg.norm(v, axis=1, keepdims=True)),
        "l2_normalize": x,
    }
    differ = int((by_norm["x / norm (2026-12-02 code)"] != x).sum())
    print(f"seed 1234: the two normalisations differ in {differ} of {x.size} values")
    attribution = []
    for norm_name, xn in by_norm.items():
        labels, centroids = faiss_fit(xn, k, 1234)
        relabelled = nearest(xn, centroids, 1)[:, 0]
        for label_kind, lab in (("last training pass", labels), ("nearest final centroid", relabelled)):
            for rule in ("old", "new"):
                m = missed(truth, names, xn, lab, centroids, rule)
                attribution.append({"normalisation": norm_name, "labels": label_kind, "rule": rule, "missed": m})
                print(f"  {norm_name:27s} {label_kind:22s} rule {rule}: {len(m)} missed {m}")
    if args.out:
        out = {
            "emeans_core": emeans_core.__version__,
            "n": n,
            "k": k,
            "threshold": args.threshold,
            "true_pairs": len(truth),
            "seeds": rows,
            "mean_missed": {"faiss_numpy_emeans": float(np.mean(old)), "emeans_core_fit": float(np.mean(new))},
            "seed_1234": {"values_differing": differ, "runs": attribution},
        }
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
