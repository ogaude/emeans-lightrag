"""Recall of the centroid-graph neighbor search (``probe_graph.py``) on the real entity names.

The 7,633 entity names of the mix graph, embedded with bge-m3 (1,024-d) and embeddinggemma-2 (768-d), read
from the local caches ``benchmarks/out/mix_names*.npz`` (not in git). Defaults of ``DedupConfig``:
``k = ceil(n / 10)`` = 764, 2 neighbor clusters, 3 epochs, GPU fit with training labels; types ignored.
Ground truth: every pair at or above the threshold (exhaustive search over all rows). For each seed, the
same clustering is probed by float32 brute force, float16 brute force (emeans-core) and the graph search
with several widths, and the blocked search counts the true pairs it finds.

    cd benchmarks; python probe_graph_real.py --out results/probe_graph_real_names.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import emeans_core
import numpy as np
import torch
from probe_graph import graph_probes

from emeans_lightrag._backend import cluster
from emeans_lightrag.entity_dedup import DedupConfig, _cluster_lists, _verify_blocks, exhaustive_pairs


def certified(x: np.ndarray, labels: np.ndarray, centroids: np.ndarray, probes: np.ndarray, width: int) -> float:
    """Share of rows whose graph result is provably the brute-force one (angular triangle inequality).

    Every centroid outside the home cluster's ``width`` nearest is at an angle of at least ``a_L`` from the
    home centroid, so at least ``a_L - angle(x, home)`` from the row. When the row's ``m``-th probed
    centroid is nearer than that, no centroid outside the list can displace it. float32, no margin for
    the float16 scores: an estimate of how often a fallback to brute force would be needed.
    """
    sims = centroids @ centroids.T
    np.fill_diagonal(sims, -2.0)
    kth = -np.partition(-sims, width - 1, axis=1)[:, width - 1] if width < sims.shape[1] else np.full(len(sims), -1.0)
    a_l = np.arccos(np.clip(kth, -1, 1))[labels]
    to_home = np.arccos(np.clip(np.einsum("ij,ij->i", x, centroids[labels]), -1, 1))
    worst = np.arccos(np.clip(np.einsum("ij,ij->i", x, centroids[probes[:, -1]]), -1, 1))
    return float((worst <= a_l - to_home).mean())


DATA = {
    "bge-m3": ("out/mix_names.npz", [0.90, 0.95]),
    "embeddinggemma-2": ("out/mix_names_gemma.npz", [0.90, 0.97]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 1, 2])
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument(
        "--extra-neighbors",
        type=int,
        nargs="*",
        default=[],
        help="also run brute fp16 and the graph search with this many more neighbor clusters",
    )
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = DedupConfig()
    m = 1 + cfg.neighbor_clusters
    rows = []
    for model, (path, thresholds) in DATA.items():
        x = emeans_core.l2_normalize(np.load(path)["vectors"], zero_rows="keep")
        n = x.shape[0]
        k = cfg.resolve_k(n)
        truths = {t: {(i, j) for i, j, _ in exhaustive_pairs(x, None, t)} for t in thresholds}
        for seed in args.seeds:
            res = cluster(x, k, backend="gpu", seed=seed, nepochs=cfg.nepochs, normalized=True)
            labels, centroids = res.labels, res.centroids
            k_eff = centroids.shape[0]
            exact = emeans_core.nearest_centroids(x, centroids, m, device="cpu")
            methods = {
                "brute fp32": exact,
                "brute fp16": emeans_core.nearest_centroids(x, centroids, m, device="gpu", precision="fp16"),
            }
            cert = {}
            for w in args.widths:
                methods[f"graph L={w}"] = graph_probes(x, labels, centroids, m, w)
                cert[f"graph L={w}"] = certified(x, labels, centroids, methods[f"graph L={w}"], w)
            for extra in args.extra_neighbors:
                mm = m + extra
                methods[f"brute fp16 +{extra}"] = emeans_core.nearest_centroids(
                    x, centroids, mm, device="gpu", precision="fp16"
                )
                for w in args.widths:
                    methods[f"graph L={w} +{extra}"] = graph_probes(x, labels, centroids, mm, w)
            exact_sets = np.sort(exact, axis=1)
            for name, probes in methods.items():
                home, visitors = _cluster_lists(labels, probes, k_eff)
                same = (
                    float((np.sort(probes, axis=1) == exact_sets).all(axis=1).mean())
                    if probes.shape == exact.shape
                    else float("nan")
                )
                for t, truth in truths.items():
                    pairs, comparisons = _verify_blocks(x, home, visitors, t, None, device="gpu")
                    found = {(i, j) for i, j, _ in pairs} & truth
                    row = {
                        "model": model,
                        "threshold": t,
                        "seed": seed,
                        "method": name,
                        "same_as_fp32": same,
                        "certified": cert.get(name),
                        "true_pairs": len(truth),
                        "found": len(found),
                        "recall": len(found) / len(truth) if truth else 1.0,
                        "comparisons": comparisons,
                    }
                    rows.append(row)
                    print(
                        f"{model:16s} t {t:.2f} seed {seed:5d} {name:14s} same {same:.4f}  "
                        f"certified {cert[name] if name in cert else float('nan'):.4f}  "
                        f"found {len(found)}/{len(truth)}  recall {row['recall']:.4f}  comparisons {comparisons:,}",
                        flush=True,
                    )
    print("\nrecall over the seeds (found / true pairs):")
    for model, (_, thresholds) in DATA.items():
        for t in thresholds:
            sel = [r for r in rows if r["model"] == model and r["threshold"] == t]
            line = "  ".join(
                f"{name} {sum(r['found'] for r in sel if r['method'] == name)}/"
                f"{sum(r['true_pairs'] for r in sel if r['method'] == name)}"
                for name in dict.fromkeys(r["method"] for r in sel)
            )
            print(f"{model:16s} t {t:.2f}  {line}")
    if args.out:
        env = {
            "emeans_core": emeans_core.__version__,
            "gpu_engine": emeans_core.backend_info()["gpu_engine"],
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "n": n,
            "cluster_size": cfg.cluster_size,
            "neighbor_clusters": cfg.neighbor_clusters,
            "nepochs": cfg.nepochs,
        }
        Path(args.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
