"""Dense piles: the streamed search of this package against ``emeans_core.connected_pairs``.

Up to commit fe81281 the streamed search was this package's own scan (the ``*_before`` results
ran from there); since then it is a wrapper around ``connected_pairs`` (``*_switched``).

A pile is ``m`` near-identical rows among ``2 m`` (every pair of the pile is similar, m²/2 pairs),
64 dimensions, threshold 0.95, 4 clusters, 1 neighbor cluster, pairs listed for groups of at most
10 rows: the case of ``tests/test_piles.py::test_pile_memory_is_linear``. Both start from the same
clustering. Each run is its own process; memory is the process's peak resident size (Linux),
before the search and at its end.

    cd benchmarks; python bench_dense_pile.py --out results/dense_pile_cpu.json
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def one(method: str, m: int, device: str) -> dict:
    import emeans_core

    from emeans_lightrag._backend import ClusterResult, cluster
    from emeans_lightrag.entity_dedup import DedupConfig, blocked_pairs

    rng = np.random.default_rng(0)
    n, d = 2 * m, 64
    x = rng.normal(size=(n, d)).astype(np.float32)
    x[:m] = x[0] + 0.01 * rng.normal(size=(m, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cfg = DedupConfig(threshold=0.95, cluster_size=10, k=4, neighbor_clusters=1, backend="cpu")
    fitted = cluster(x, 4, backend="cpu", seed=cfg.seed, nepochs=cfg.nepochs)
    res = ClusterResult(fitted.labels, fitted.centroids, device)
    if device == "gpu":  # load torch and warm the GPU before the baseline
        emeans_core.connected_pairs(x[:200], 0.95, device="gpu")
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    if method == "lightrag":
        out = blocked_pairs(x, None, cfg, clustering=res, all_pairs=False)
        count = out.n_pairs
    else:
        out = emeans_core.connected_pairs(
            x,
            cfg.threshold,
            blocking=(res.labels, res.centroids),
            neighbor_clusters=1,
            neighbor_precision="fp16" if device == "gpu" else "fp32",
            list_pairs_up_to=cfg.max_group_size,
            device=device,
        )
        count = int(out.pair_count)
    seconds = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "method": method,
        "m": m,
        "device": device,
        "seconds": seconds,
        "peak_mb": peak / 1024,
        "before_mb": before / 1024,
        "pairs": count,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--piles", type=int, nargs="+", default=[3000, 6000, 9000])
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--one", nargs=2, metavar=("METHOD", "M"))
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.one:
        print(json.dumps(one(args.one[0], int(args.one[1]), args.device)))
        return
    import emeans_core

    rows = []
    for m in args.piles:
        for method in ("lightrag", "core"):
            cmd = [sys.executable, __file__, "--device", args.device, "--one", method, str(m)]
            line = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
            r = json.loads(line)
            rows.append(r)
            print(
                f"pile {m:6d}  {method:8s} {args.device}  {r['seconds']:6.2f} s  peak {r['peak_mb']:6.0f} MB "
                f"(before search {r['before_mb']:.0f})  pairs {r['pairs']:,}",
                flush=True,
            )
    if args.out:
        env = {"emeans_core": emeans_core.__version__, "device": args.device}
        Path(args.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
