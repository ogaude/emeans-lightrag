"""GPU clustering with FP32 labels against the labels of the last training pass (``fit(labels=...)``).

Same data, ``k = n / 10``, 3 epochs, BF16 training, sampled seeds, warm (one untimed run first).
Recall counts every planted pair at or above the threshold, not a row sample: the blocked
search (all pairs, GPU) must find it with 0 or 2 neighbor clusters.

    python benchmarks/compare_train_labels.py --n 500000 --out benchmarks/results/train_labels_500k_gpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import emeans_core
import numpy as np
from bench_blocking import make_data

from emeans_lightrag._backend import ClusterResult
from emeans_lightrag.entity_dedup import DedupConfig, blocked_pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 1, 2])
    ap.add_argument("--out")
    args = ap.parse_args()
    x, planted = make_data(args.n, args.dim, planted=True)
    x = emeans_core.l2_normalize(x, zero_rows="keep")
    k = args.n // 10
    sims = np.einsum("ij,ij->i", x[planted[:, 0]], x[planted[:, 1]])
    truth = {tuple(sorted(p)) for p in planted[sims >= args.threshold].tolist()}
    print(f"n {args.n}  k {k}  planted pairs >= {args.threshold}: {len(truth)}", flush=True)

    def fit(labels: str, seed: int) -> emeans_core.FitOutput:
        return emeans_core.fit(
            x, k, spherical=True, device="gpu", precision="bf16", init="sample", nepochs=3, seed=seed, labels=labels
        )

    fit("train", args.seeds[0])  # warm-up
    rows = []
    for idx, seed in enumerate(args.seeds):
        order = ("fp32", "train") if idx % 2 == 0 else ("train", "fp32")
        for labels in order:
            t0 = time.perf_counter()
            out = fit(labels, seed)
            seconds = time.perf_counter() - t0
            res = ClusterResult(out.labels, out.centroids, "gpu")
            missed = {}
            for nb in (0, 2):
                cfg = DedupConfig(k=k, neighbor_clusters=nb, threshold=args.threshold)
                found = {(i, j) for i, j, _ in blocked_pairs(x, None, cfg, clustering=res).pairs}
                missed[nb] = len(truth - found)
            row = {
                "labels": labels,
                "seed": seed,
                "seconds": seconds,
                "train_s": out.info["train_ns"] / 1e9,
                "assign_s": out.info["assign_ns"] / 1e9,
                "missed_0": missed[0],
                "missed_2": missed[2],
                "truth": len(truth),
            }
            rows.append(row)
            print(
                f"labels {labels:5s} seed {seed:5d}  {seconds:6.2f} s  (train {row['train_s']:.2f}, "
                f"assign {row['assign_s']:.2f})  missed@0 {missed[0]}  missed@2 {missed[2]} of {len(truth)}",
                flush=True,
            )
    for labels in ("fp32", "train"):
        sel = [r for r in rows if r["labels"] == labels]
        print(
            f"{labels:5s} median {np.median([r['seconds'] for r in sel]):.2f} s  "
            f"missed@0 {sum(r['missed_0'] for r in sel)}  missed@2 {sum(r['missed_2'] for r in sel)} "
            f"of {len(truth) * len(sel)}"
        )
    if args.out:
        import torch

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
