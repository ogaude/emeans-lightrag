"""Neighbor-cluster choice: brute force over every centroid against a search limited by a centroid graph.

Brute force (what ``emeans_core.nearest_centroids(precision="fp16")`` does): every row against all k
centroids. Graph: the ``L`` nearest centroids of every centroid first (k x k, float16 on the GPU), then
each row only against its home cluster's ``L`` neighbors (and the home cluster itself). Same data and
clustering as ``profile_blocking.py`` (500 000 x 768, k = n / 10, GPU fit, training labels).

Reported per method: time (warm, best of 3), rows whose 3 probed clusters match the float32 brute force
as a set, comparisons, and planted pairs at or above the threshold the blocked search misses.

    cd benchmarks; python probe_graph.py --out results/probe_graph_500k_gpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import emeans_core
import numpy as np
import torch
from bench_blocking import make_data

from emeans_lightrag._backend import cluster
from emeans_lightrag.entity_dedup import _cluster_lists, _verify_blocks


def timed(fn, repeat: int = 3):
    fn()
    best, out = float("inf"), None
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best, out


def graph_probes(x: np.ndarray, labels: np.ndarray, centroids: np.ndarray, m: int, width: int) -> np.ndarray:
    dev = torch.device("cuda")
    c = torch.from_numpy(centroids).to(dev).half()
    k = c.shape[0]
    nbrs = []
    for s in range(0, k, 8192):
        nbrs.append(torch.topk(c[s : s + 8192] @ c.T, min(width + 1, k), dim=1).indices)
    graph = torch.cat(nbrs)  # (k, width + 1), the centroid itself first (or tied)
    lab = torch.from_numpy(labels).to(dev)
    out = []
    step = 32768
    for s in range(0, x.shape[0], step):
        xs = torch.from_numpy(x[s : s + step]).to(dev).half()
        cand = graph[lab[s : s + step]]  # (b, width + 1)
        scores = torch.einsum("bd,bld->bl", xs, c[cand])
        top = torch.topk(scores, min(m, cand.shape[1]), dim=1).indices
        out.append(torch.gather(cand, 1, top))
    return torch.cat(out).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--out")
    args = ap.parse_args()
    x, planted = make_data(args.n, args.dim, planted=True)
    x = emeans_core.l2_normalize(x, zero_rows="keep")
    k = args.n // 10
    res = cluster(x, k, backend="gpu", nepochs=3, normalized=True)
    labels, centroids = res.labels, res.centroids
    sims = np.einsum("ij,ij->i", x[planted[:, 0]], x[planted[:, 1]])
    truth = {(min(a, b), max(a, b)) for a, b in planted[sims >= args.threshold].tolist()}
    m = 3  # 2 neighbor clusters, as the default DedupConfig

    exact = emeans_core.nearest_centroids(x, centroids, m, device="gpu", precision="fp32")
    exact_sets = np.sort(exact, axis=1)

    methods = {"brute fp16": lambda: emeans_core.nearest_centroids(x, centroids, m, device="gpu", precision="fp16")}
    for w in args.widths:
        methods[f"graph L={w}"] = lambda w=w: graph_probes(x, labels, centroids, m, w)
    rows = []
    for name, fn in methods.items():
        seconds, probes = timed(fn)
        same = float((np.sort(probes, axis=1) == exact_sets).all(axis=1).mean())
        home, visitors = _cluster_lists(labels, probes, k)
        pairs, comparisons = _verify_blocks(x, home, visitors, args.threshold, None, device="gpu")
        found = {(i, j) for i, j, _ in pairs}
        row = {
            "method": name,
            "seconds": seconds,
            "same_as_fp32": same,
            "comparisons": comparisons,
            "pairs": len(pairs),
            "planted_missed": len(truth - found),
            "planted": len(truth),
        }
        rows.append(row)
        print(
            f"{name:12s} {seconds:6.3f} s  same 3 clusters as fp32 {same:.4f}  comparisons {comparisons:,}  "
            f"pairs {len(pairs)}  planted missed {row['planted_missed']} of {len(truth)}",
            flush=True,
        )
    if args.out:
        env = {
            "emeans_core": emeans_core.__version__,
            "gpu_engine": emeans_core.backend_info()["gpu_engine"],
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "n": args.n,
            "dim": args.dim,
            "k": k,
            "threshold": args.threshold,
        }
        Path(args.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
