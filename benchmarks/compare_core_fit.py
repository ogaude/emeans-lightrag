"""Why the GPU backend calls e-means directly: ``emeans_core.fit`` against ``_backend.cluster``.

Same data, ``k = n / 10``, 3 epochs, sampled seeds; warm (one untimed run first).
``--device cpu`` compares with a direct ``NumpyEmeans`` call instead.

    python benchmarks/compare_core_fit.py --n 500000 --out benchmarks/results/core_fit_500k.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import emeans_core
import numpy as np
from bench_blocking import make_data

from emeans_lightrag._backend import ClusterResult, _normalize, cluster
from emeans_lightrag.entity_dedup import DedupConfig, blocking_recall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--out")
    args = ap.parse_args()
    x = _normalize(make_data(args.n, args.dim))
    k = args.n // 10

    def direct() -> tuple[np.ndarray, np.ndarray, dict]:
        if args.device == "gpu":
            res = cluster(x, k, backend="gpu", nepochs=3)
            return res.labels, res.centroids, {"train": res.seconds}
        from faiss.contrib.e_means import NumpyEmeans

        centroids, labels = NumpyEmeans(x.shape[1], k, nepochs=3, seed=1234, spherical=True).train(x)
        return np.asarray(labels, np.int64).reshape(-1), np.asarray(centroids, np.float32), {}

    def core(precision: str):
        def run() -> tuple[np.ndarray, np.ndarray, dict]:
            out = emeans_core.fit(
                x, k, spherical=True, device=args.device, precision=precision, init="sample", nepochs=3
            )
            return out.labels, out.centroids, {s: out.info[f"{s}_ns"] / 1e9 for s in ("train", "assign")}

        return run

    runs = {"direct": direct, "core fp32": core("fp32")}
    if args.device == "gpu":
        runs |= {"core bf16": core("bf16"), "core fp16": core("fp16")}
    rows = []
    for name, run in runs.items():
        run()
        t0 = time.perf_counter()
        labels, centroids, detail = run()
        seconds = time.perf_counter() - t0
        res = ClusterResult(labels, centroids, args.device)
        recall = [
            blocking_recall(x, None, DedupConfig(k=k, neighbor_clusters=nb), clustering=res).recall for nb in (0, 2)
        ]
        rows.append({"run": name, "seconds": seconds, "detail": detail, "recall_0": recall[0], "recall_2": recall[1]})
        steps = "  ".join(f"{s} {v:.2f}" for s, v in detail.items())
        print(f"{name:10s} {seconds:7.2f} s  recall@0 {recall[0]:.4f}  recall@2 {recall[1]:.4f}  {steps}", flush=True)
    if args.out:
        env = {"emeans_core": emeans_core.__version__, "n": args.n, "k": k, "device": args.device}
        Path(args.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
