"""The streamed blocked search (``blocked_pairs(all_pairs=False)``) against ``emeans_core.connected_pairs``.

Up to commit fe81281 the streamed search was this package's own scan; since then it is a
wrapper around ``connected_pairs``, so a run at the current commit compares the wrapper with
a direct call. The ``*_core025`` result compared the scan (run from fe81281) with 0.2.5.

Same rows (shuffled, so planted copies are not next to their sources), same clustering
(GPU, bf16, training labels, ``k = n / 10``, 3 epochs), threshold 0.95, 2 neighbor clusters,
pairs listed for groups of at most ``max_group_size`` rows. Both sides start from the
clustering: the neighbor-cluster choice (float16 on the GPU, float32 on the CPU), the
comparisons, the groups and the listed pairs are timed. Warm (one untimed run of each first),
the two alternate, median of ``--repeat`` runs.

Checked between the two: groups, pair count, comparisons, per-row highest and lowest
similarity, listed pairs, and every planted pair at or above the threshold.

    cd benchmarks; python compare_connected_pairs.py --n 500000 --out results/connected_pairs_500k_gpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import emeans_core
import numpy as np
from bench_blocking import make_data

from emeans_lightrag._backend import ClusterResult, cluster
from emeans_lightrag.entity_dedup import DedupConfig, blocked_pairs


def core_listed(groups: emeans_core.PairGroups, max_group_size: int) -> set[tuple[int, int]]:
    """The pairs the streamed search lists, from a ``PairGroups``: every pair of the small groups,
    each paired row's best pair in the larger ones."""
    listed = {(int(i), int(j)) for i, j in zip(groups.pairs[0], groups.pairs[1], strict=True)}
    paired = np.flatnonzero(groups.partner >= 0)
    size = np.bincount(groups.group[paired], minlength=groups.group.size)
    big = paired[size[groups.group[paired]] > max_group_size]
    p = groups.partner[big]
    listed.update(zip(np.minimum(big, p).tolist(), np.maximum(big, p).tolist(), strict=True))
    return listed


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    pairs = np.unique(np.stack([ia, ib], axis=1), axis=0)
    return pairs.shape[0] == ia.max() + 1 == ib.max() + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()

    x, planted = make_data(args.n, args.dim, planted=True)
    perm = np.random.default_rng(1).permutation(args.n)
    x = emeans_core.l2_normalize(x[perm], zero_rows="keep")
    where = np.empty_like(perm)
    where[perm] = np.arange(args.n)
    planted = where[planted]
    sims = np.einsum("ij,ij->i", x[planted[:, 0]], x[planted[:, 1]])
    truth = {(min(a, b), max(a, b)) for a, b in planted[sims >= args.threshold].tolist()}

    config = DedupConfig(threshold=args.threshold, neighbor_clusters=2)
    k = config.resolve_k(args.n)
    fitted = cluster(x, k, backend="gpu", seed=config.seed, nepochs=config.nepochs)
    clustering = ClusterResult(fitted.labels, fitted.centroids, args.device)
    print(f"n {args.n}  k {k}  device {args.device}  planted pairs >= {args.threshold}: {len(truth)}", flush=True)

    def ours():
        return blocked_pairs(x, None, config, clustering=clustering, all_pairs=False)

    def core():
        return emeans_core.connected_pairs(
            x,
            args.threshold,
            blocking=(clustering.labels, clustering.centroids),
            neighbor_clusters=config.neighbor_clusters,
            neighbor_precision="fp16" if args.device == "gpu" else "fp32",
            list_pairs_up_to=config.max_group_size,
            zero_rows="keep",
            device=args.device,
        )

    runs = {"lightrag": ours, "core": core}
    for fn in runs.values():
        fn()
    times: dict[str, list[float]] = {name: [] for name in runs}
    results = {}
    for rep in range(args.repeat):
        for name in runs if rep % 2 == 0 else reversed(list(runs)):
            t0 = time.perf_counter()
            results[name] = runs[name]()
            times[name].append(time.perf_counter() - t0)
    ours_out, core_out = results["lightrag"], results["core"]

    ours_listed = {(i, j) for i, j, _ in ours_out.pairs}
    c_listed = core_listed(core_out, config.max_group_size)
    paired_o = ours_out.row_max > -np.inf
    paired_c = core_out.partner >= 0
    both = paired_o & paired_c
    checks = {
        "same_groups": bool(same_partition(ours_out.components, core_out.group)),
        "pair_count": [ours_out.n_pairs, int(core_out.pair_count)],
        "comparisons": [ours_out.n_comparisons, int(core_out.comparisons)],
        "paired_rows": [int(paired_o.sum()), int(paired_c.sum())],
        "max_abs_diff_highest": float(np.max(np.abs(ours_out.row_max[both] - core_out.highest[both]), initial=0)),
        "max_abs_diff_lowest": float(np.max(np.abs(ours_out.row_min[both] - core_out.lowest[both]), initial=0)),
        "listed_pairs": [len(ours_listed), len(c_listed)],
        "listed_only_lightrag": len(ours_listed - c_listed),
        "listed_only_core": len(c_listed - ours_listed),
        "planted_missed": [len(truth - ours_listed), len(truth - c_listed)],
    }
    rows = {name: {"median_s": float(np.median(t)), "runs_s": t} for name, t in times.items()}
    for name, r in rows.items():
        runs_s = ", ".join(f"{s:.2f}" for s in r["runs_s"])
        print(f"{name:9s} median {r['median_s']:6.2f} s  ({runs_s})", flush=True)
    for key, val in checks.items():
        print(f"  {key}: {val}  [lightrag, core]" if isinstance(val, list) else f"  {key}: {val}")
    if args.out:
        env = {
            "emeans_core": emeans_core.__version__,
            "gpu_engine": emeans_core.backend_info()["gpu_engine"],
            "n": args.n,
            "dim": args.dim,
            "k": k,
            "threshold": args.threshold,
            "device": args.device,
            "neighbor_clusters": config.neighbor_clusters,
            "max_group_size": config.max_group_size,
            "planted_truth": len(truth),
        }
        Path(args.out).write_text(json.dumps({"env": env, "times": rows, "checks": checks}, indent=1))


if __name__ == "__main__":
    main()
