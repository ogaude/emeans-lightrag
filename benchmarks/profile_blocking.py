# ruff: noqa: B023  (each lambda is called immediately, inside its loop iteration)
"""Time each stage of the blocked search on the GPU (warm), to find the bottleneck.

python benchmarks/profile_blocking.py --n 500000 --out benchmarks/results/profile_500k.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import emeans_core
import torch
from bench_blocking import make_data

from emeans_lightrag._backend import cluster
from emeans_lightrag.entity_dedup import _cluster_lists, _verify_blocks


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument(
        "--precision",
        default="highest",
        choices=["highest", "high", "medium"],
        help="torch.set_float32_matmul_precision for the run; below highest the pair check verifies on the CPU",
    )
    ap.add_argument("--out")
    args = ap.parse_args()
    torch.set_float32_matmul_precision(args.precision)
    x = make_data(args.n, args.dim)
    k = args.n // 10
    stages = {}
    for _run in ("warm-up", "timed"):
        stages["normalize"], xn = timed(lambda: emeans_core.l2_normalize(x, zero_rows="keep"))
        stages["cluster"], res = timed(lambda: cluster(xn, k, backend="gpu", nepochs=3, normalized=True))
        stages["find_probes"], probes = timed(
            lambda: emeans_core.find_probes(
                xn, res.labels, res.centroids, 2, unit_rows=True, zero_rows="keep", device="gpu", precision="fp16"
            )
        )
        stages["cluster_lists"], (home, vis) = timed(lambda: _cluster_lists(res.labels, probes, k))
        stages["verify_blocks"], (pairs, cmp) = timed(
            lambda: _verify_blocks(xn, home, vis, args.threshold, None, "gpu")
        )
    total = sum(stages.values())
    for name, s in stages.items():
        print(f"{name:18s} {s:7.2f} s  {100 * s / total:5.1f} %")
    print(f"{'total':18s} {total:7.2f} s   pairs {len(pairs)}  comparisons {cmp:,}")
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {"n": args.n, "k": k, "precision": args.precision, "stages": stages, "pairs": len(pairs)}, indent=1
            )
        )


if __name__ == "__main__":
    main()
