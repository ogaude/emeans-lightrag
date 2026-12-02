"""Time to a usable clustering: e-means epochs vs k-means iterations, for dedup blocking.

e-means (mini-batch, with a step-size schedule) is meant to reach the quality of
many Lloyd k-means iterations in a few epochs. This measures it on the dedup
blocking task, with the blocking defaults (``k = n / 10``, spherical, unit
vectors):

- ``seconds``: clustering only (warm: one untimed run per size first, so Triton
  kernel compilation is not counted).
- ``quality``: mean cosine between each vector and its assigned centroid
  (higher is tighter clusters), with the labels the method returns.
- ``recall@0`` / ``recall@2``: blocking recall against exhaustive search with 0
  and 2 neighbor clusters. ``recall@0`` is the sensitive one: it only counts
  duplicate pairs that landed in the *same* cluster.

Methods: e-means GPU (emeans-rocm) and CPU (faiss.contrib.e_means) by epochs;
k-means by full Lloyd iterations: on the GPU (plain torch implementation, same
spherical update, random init) and on the CPU (faiss ``Kmeans``); sklearn
``MiniBatchKMeans`` by epochs (``max_iter`` = passes over the data, early
stopping off). CPU methods are skipped above ``--cpu-max`` rows.

Data: the synthetic topic mixture of ``bench_blocking.py`` and, if given, a real
``.npz`` of entity-name embeddings written by ``--name-cache``.

    python benchmarks/bench_epochs.py --sizes 50000,200000,500000 \
        --real benchmarks/out/mix_names.npz --out benchmarks/results/epochs_rx9060xt.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from bench_blocking import make_data

from emeans_lightrag._backend import ClusterResult, _run_cpu, _run_gpu, gpu_available
from emeans_lightrag.entity_dedup import DedupConfig, blocking_recall


def torch_lloyd(x: np.ndarray, k: int, niter: int, seed: int) -> ClusterResult:
    """Spherical Lloyd k-means on the GPU: assign by max cosine, centroid = normalized mean."""
    import torch

    xt = torch.from_numpy(x).to("cuda")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c = xt[torch.randperm(xt.shape[0], generator=gen)[:k].to("cuda")].clone()
    chunk = max(1, int(2**28 // max(1, k)))  # ~1 GB of fp32 scores per block
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    labels = torch.empty(xt.shape[0], dtype=torch.int64, device="cuda")
    for it in range(niter + 1):
        for s in range(0, xt.shape[0], chunk):
            labels[s : s + chunk] = (xt[s : s + chunk] @ c.T).argmax(dim=1)
        if it == niter:
            break
        sums = torch.zeros_like(c).index_add_(0, labels, xt)
        counts = torch.bincount(labels, minlength=k)
        empty = counts == 0
        sums[empty] = c[empty]  # keep empty centroids where they were
        c = torch.nn.functional.normalize(sums, dim=1)
    torch.cuda.synchronize()
    return ClusterResult(
        labels=labels.cpu().numpy(),
        centroids=c.cpu().numpy(),
        backend="gpu",
        detail={"library": "torch lloyd"},
        seconds=time.perf_counter() - t0,
    )


def faiss_lloyd(x: np.ndarray, k: int, niter: int, seed: int) -> ClusterResult:
    import faiss

    km = faiss.Kmeans(x.shape[1], k, niter=niter, spherical=True, seed=seed, max_points_per_centroid=1 << 30)
    t0 = time.perf_counter()
    km.train(x)
    _, labels = km.index.search(x, 1)
    return ClusterResult(
        labels=labels.reshape(-1).astype(np.int64),
        centroids=km.centroids.astype(np.float32),
        backend="cpu",
        detail={"library": "faiss Kmeans"},
        seconds=time.perf_counter() - t0,
    )


def sklearn_minibatch(x: np.ndarray, k: int, epochs: int, seed: int) -> ClusterResult:
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        n_init=1,
        max_iter=epochs,
        batch_size=4096,
        tol=0.0,
        max_no_improvement=None,
        init="random",
    )
    t0 = time.perf_counter()
    km.fit(x)
    c = km.cluster_centers_.astype(np.float32)
    c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    return ClusterResult(
        labels=km.labels_.astype(np.int64),
        centroids=c,
        backend="cpu",
        detail={"library": "sklearn MiniBatchKMeans"},
        seconds=time.perf_counter() - t0,
    )


def quality(x: np.ndarray, res: ClusterResult) -> float:
    c = res.centroids / np.maximum(np.linalg.norm(res.centroids, axis=1, keepdims=True), 1e-12)
    return float(np.einsum("ij,ij->i", x, c[res.labels]).mean())


def measure(x, res, threshold, sample, seed) -> dict:
    out = {"seconds": round(res.seconds, 4), "quality": round(quality(x, res), 5)}
    for nb in (0, 2):
        cfg = DedupConfig(threshold=threshold, cluster_size=10, neighbor_clusters=nb, cross_type=True)
        r = blocking_recall(x, None, cfg, sample_size=sample, seed=seed, clustering=res)
        out[f"recall@{nb}"] = round(r.recall, 4)
        out[f"comparisons@{nb}"] = r.comparisons
        out["true_pairs"] = r.true_pairs
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="50000,200000,500000")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--real", help=".npz of name embeddings (names, vectors)")
    ap.add_argument("--threshold", type=float, default=0.92, help="synthetic data")
    ap.add_argument("--real-threshold", type=float, default=0.90)
    ap.add_argument("--emeans-epochs", default="1,2,3,5")
    ap.add_argument("--kmeans-iters", default="1,2,5,10,25")
    ap.add_argument("--cpu-max", type=int, default=50_000)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out")
    args = ap.parse_args()

    datasets = []
    if args.real:
        with np.load(args.real) as d:
            v = d["vectors"].astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        datasets.append((f"real:{Path(args.real).name}", v, args.real_threshold))
    for n in (int(s) for s in args.sizes.split(",") if s):
        datasets.append((f"synthetic:{n}", make_data(n, args.dim), args.threshold))

    ep = [int(e) for e in args.emeans_epochs.split(",")]
    it = [int(i) for i in args.kmeans_iters.split(",")]
    gpu = gpu_available()
    rows = []
    for name, x, th in datasets:
        n = x.shape[0]
        k = max(1, n // 10)
        cpu_ok = n <= args.cpu_max
        runs = []
        if gpu:
            _run_gpu(x, k, args.seed, 1)  # warm-up: Triton compiles for this shape
            torch_lloyd(x, k, 1, args.seed)
            runs += [("e-means GPU", "epochs", e, lambda e=e, x=x, k=k: _run_gpu(x, k, args.seed, e)) for e in ep]
            runs += [
                ("k-means GPU (torch Lloyd)", "iterations", i, lambda i=i, x=x, k=k: torch_lloyd(x, k, i, args.seed))
                for i in it
            ]
        if cpu_ok:
            runs += [("e-means CPU", "epochs", e, lambda e=e, x=x, k=k: _run_cpu(x, k, args.seed, e)) for e in ep]
            runs += [
                ("k-means CPU (faiss)", "iterations", i, lambda i=i, x=x, k=k: faiss_lloyd(x, k, i, args.seed))
                for i in it
            ]
            runs += [
                ("sklearn MiniBatchKMeans", "epochs", i, lambda i=i, x=x, k=k: sklearn_minibatch(x, k, i, args.seed))
                for i in it
            ]
        print(f"== {name}: n={n}, k={k}, threshold={th}", flush=True)
        for method, unit, steps, fn in runs:
            res = fn()
            row = {"data": name, "n": n, "k": k, "threshold": th, "method": method, "unit": unit, "steps": steps}
            row.update(measure(x, res, th, args.sample, args.seed))
            rows.append(row)
            print(
                f"  {method:26s} {steps:>3} {unit:10s} {row['seconds']:>8.2f}s  quality {row['quality']:.4f}  "
                f"recall@0 {row['recall@0']:.3f}  recall@2 {row['recall@2']:.3f}  (true pairs {row['true_pairs']})",
                flush=True,
            )
    if args.out:
        meta = {"host": platform.node(), "gpu": None, "args": vars(args)}
        if gpu:
            import torch

            meta["gpu"] = torch.cuda.get_device_name(0)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
