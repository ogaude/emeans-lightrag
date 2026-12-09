"""Blocking-step runtime and recall vs entity count: e-means GPU, e-means CPU, sklearn, exhaustive.

Synthetic data: ``n`` unit vectors drawn around ``n / 40`` topic centres (so the
clusters are not uniform noise), plus 2 % planted near-duplicates. Recall is
measured against exhaustive search on a 2 000-row sample, as the CLI's
``recall`` command does.

Timings are wall-clock for the whole ``cluster()`` call (host->device copy and
result copy included) and for the whole blocked search (cluster + candidate
verification, on the GPU with the gpu backend). Each GPU configuration is run once to warm up (Triton
compiles kernels on first use) and then timed; the cold time is reported too.

    python benchmarks/bench_blocking.py --sizes 2000,10000,50000,200000 --dim 768 --out benchmarks/out/blocking.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from emeans_lightrag._backend import cluster, gpu_available
from emeans_lightrag.entity_dedup import DedupConfig, blocked_pairs, blocking_recall


def make_data(n: int, d: int, seed: int = 0, dup_rate: float = 0.02, planted: bool = False):
    """Topic mixture with realistic similarity levels.

    Rows of one topic have cosine ~0.5 with each other (entity embeddings of a
    domain are not orthogonal); planted duplicates have cosine spread over
    ~0.90-0.995, so some fall below a 0.92 threshold, as real variants do.
    With ``planted`` it also returns the ``(source, copy)`` row pairs it planted.
    """
    rng = np.random.default_rng(seed)
    n_topics = max(2, n // 40)
    centres = rng.normal(size=(n_topics, d)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    n_dup = int(n * dup_rate)
    n_base = n - n_dup
    topic = rng.integers(0, n_topics, size=n_base)
    noise = rng.normal(size=(n_base, d)).astype(np.float32) / np.sqrt(d)
    x = centres[topic] + noise
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    dup_src = rng.choice(n_base, size=n_dup, replace=False)
    ratio = rng.uniform(0.1, 0.48, size=(n_dup, 1)).astype(np.float32)
    dupes = x[dup_src] + ratio * rng.normal(size=(n_dup, d)).astype(np.float32) / np.sqrt(d)
    x = np.vstack([x, dupes]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if planted:
        return x, np.stack([dup_src, np.arange(n_base, n)], axis=1).astype(np.int64)
    return x


def time_call(fn, repeat: int = 1) -> tuple[float, object]:
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def exhaustive_seconds(x: np.ndarray, threshold: float, max_n: int) -> float | None:
    """Brute-force all-pairs time; extrapolated quadratically above ``max_n``."""
    n = x.shape[0]
    m = min(n, max_n)
    sub = x[:m]
    t0 = time.perf_counter()
    for s in range(0, m, 4096):
        sims = sub[s : s + 4096] @ sub.T
        np.nonzero(sims >= threshold)
    t = time.perf_counter() - t0
    return t * (n / m) ** 2


def exhaustive_gpu_seconds(x: np.ndarray, threshold: float) -> float | None:
    """All-pairs on the GPU with torch (FP32 matmul, chunked): the honest GPU baseline."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    xt = torch.from_numpy(x).to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    xt = torch.from_numpy(x).to("cuda")
    count = 0
    step = max(256, int(2e9 // (4 * xt.shape[0])))  # ~2 GB of similarities per chunk
    for s in range(0, xt.shape[0], step):
        sims = xt[s : s + step] @ xt.T
        count += int((sims >= threshold).sum().item())
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="2000,10000,50000,200000")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--cluster-size", type=int, default=10)
    ap.add_argument("--neighbor-clusters", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--backends", default="gpu,cpu,sklearn")
    ap.add_argument("--sklearn-max", type=int, default=200_000)
    ap.add_argument("--exhaustive-max", type=int, default=50_000)
    ap.add_argument("--out")
    args = ap.parse_args()

    backends = [b for b in args.backends.split(",") if b != "gpu" or gpu_available()]
    rows = []
    env = {"python": platform.python_version(), "machine": platform.machine(), "gpu": None}
    if "gpu" in backends:
        import torch

        env["gpu"] = torch.cuda.get_device_name(0)
        env["torch"] = torch.__version__
    print(json.dumps(env))
    hdr = f"{'n':>8} {'k':>6} {'backend':>8} {'cold_s':>8} {'cluster_s':>9} {'search_s':>9} {'recall':>7}"
    print(hdr + f" {'exh_cpu':>9} {'exh_gpu':>8}")
    for n in [int(s) for s in args.sizes.split(",")]:
        x = make_data(n, args.dim)
        exh = exhaustive_seconds(x, args.threshold, args.exhaustive_max)
        exh_gpu = exhaustive_gpu_seconds(x, args.threshold) if gpu_available() else None
        for backend in backends:
            if backend == "sklearn" and n > args.sklearn_max:
                continue
            cfg = DedupConfig(
                threshold=args.threshold,
                cluster_size=args.cluster_size,
                neighbor_clusters=args.neighbor_clusters,
                backend=backend,
            )
            k = cfg.resolve_k(n)
            cold, _ = time_call(lambda: cluster(x, k, backend=backend))  # noqa: B023
            warm, res = time_call(lambda: cluster(x, k, backend=backend), repeat=2)  # noqa: B023
            search_s, search = time_call(lambda: blocked_pairs(x, None, cfg, clustering=res))  # noqa: B023
            rec = blocking_recall(x, None, cfg, sample_size=2000, clustering=res)
            row = {
                "n": n,
                "d": args.dim,
                "k": k,
                "backend": backend,
                "detail": res.detail,
                "cold_seconds": cold,
                "cluster_seconds": warm,
                "verify_seconds": search_s,
                "total_seconds": warm + search_s,
                "recall": rec.recall,
                "true_pairs_in_sample": rec.true_pairs,
                "comparisons": search.n_comparisons,
                "exhaustive_cpu_seconds_est": exh,
                "exhaustive_gpu_seconds": exh_gpu,
            }
            rows.append(row)
            print(
                f"{n:>8} {k:>6} {backend:>8} {cold:>8.2f} {warm:>9.2f} {warm + search_s:>9.2f} "
                f"{rec.recall:>7.3f} {exh:>9.2f} {exh_gpu if exh_gpu is not None else float('nan'):>8.2f}",
                flush=True,
            )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"env": env, "args": vars(args), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
