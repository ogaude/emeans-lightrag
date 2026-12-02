"""Clustering backends: e-means on GPU, e-means on CPU, and fallbacks.

Every backend answers the same question: given unit-norm float32 rows, return
one cluster label per row and the cluster centroids. The callers only use the
clustering as a *blocking* step (which rows are compared with which), so the
exact clustering quality matters only through the recall that
``entity_dedup.blocking_recall`` measures.

Import rules: importing this module never imports torch, faiss or emeans_rocm.
Each backend imports its library when it is first used, so a CPU-only install
without any extra still works through the ``numpy`` backend.

Backends, in the order ``"auto"`` tries them:

- ``"gpu"``: ``Emeans`` from ``emeans_rocm`` (AMD ROCm and NVIDIA) or from
  ``faiss.contrib.e_means`` (NVIDIA), on a torch device that is a GPU.
- ``"cpu"``: ``NumpyEmeans`` from ``emeans_rocm`` or ``faiss.contrib.e_means``
  (faiss-cpu >= 1.16.0).
- ``"numpy"``: a few spherical Lloyd iterations in plain numpy. Slow on large
  inputs, but needs nothing beyond numpy.

``"sklearn"`` (``MiniBatchKMeans``) is never picked by ``"auto"``: it is a
benchmark baseline.
"""

from __future__ import annotations

import importlib
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BACKENDS = ("auto", "gpu", "cpu", "numpy", "sklearn")


@dataclass
class ClusterResult:
    labels: np.ndarray  # (n,) int64
    centroids: np.ndarray  # (k, d) float32, unit norm when spherical
    backend: str  # the backend that ran: gpu / cpu / numpy / sklearn
    detail: dict[str, Any] = field(default_factory=dict)  # library, assignment backend, ...
    seconds: float = 0.0


class BackendUnavailable(RuntimeError):
    """The requested backend cannot run on this machine."""


def _import_emeans_module():
    """The e-means module to use: the ROCm fork first, then faiss's copy."""
    errors = []
    for name in ("emeans_rocm", "faiss.contrib.e_means"):
        try:
            return importlib.import_module(name), name
        except ImportError as exc:  # pragma: no cover - depends on the install
            errors.append(f"{name}: {exc}")
    raise BackendUnavailable(
        "e-means is not installed (pip install 'emeans-lightrag[emeans]' for faiss-cpu>=1.16, "
        "or 'emeans-rocm' for the GPU path). Tried " + "; ".join(errors)
    )


def gpu_available() -> bool:
    """True when torch is importable and sees a GPU ("cuda" also means ROCm)."""
    if os.environ.get("EMEANS_LIGHTRAG_DISABLE_GPU"):
        return False
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - broken driver stacks
        return False


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def _run_gpu(x: np.ndarray, k: int, seed: int, nepochs: int) -> ClusterResult:
    if not gpu_available():
        raise BackendUnavailable("torch with a visible GPU is required for the gpu backend")
    import torch

    module, module_name = _import_emeans_module()
    em = module.Emeans(x.shape[1], k, nepochs=nepochs, seed=seed, spherical=True)
    xt = torch.from_numpy(x).to("cuda")
    t0 = time.perf_counter()
    centroids, labels = em.train(xt)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    recipe = getattr(em, "recipe", {}) or {}
    return ClusterResult(
        labels=labels.detach().to("cpu").numpy().astype(np.int64),
        centroids=centroids.detach().to("cpu", torch.float32).numpy(),
        backend="gpu",
        detail={
            "library": module_name,
            "assignment_backend": recipe.get("assignment_backend"),
            "device": torch.cuda.get_device_name(0),
        },
        seconds=seconds,
    )


def _run_cpu(x: np.ndarray, k: int, seed: int, nepochs: int) -> ClusterResult:
    module, module_name = _import_emeans_module()
    em = module.NumpyEmeans(x.shape[1], k, nepochs=nepochs, seed=seed, spherical=True)
    t0 = time.perf_counter()
    centroids, labels = em.train(x)
    seconds = time.perf_counter() - t0
    if labels is None:  # capture_assignments=False would give None; be explicit
        labels = em.assign(x)
    return ClusterResult(
        labels=np.asarray(labels, dtype=np.int64).reshape(-1),
        centroids=np.asarray(centroids, dtype=np.float32),
        backend="cpu",
        detail={"library": module_name},
        seconds=seconds,
    )


def _run_numpy(x: np.ndarray, k: int, seed: int, nepochs: int) -> ClusterResult:
    """Spherical Lloyd's iterations; the dependency-free fallback."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    t0 = time.perf_counter()
    centroids = x[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max(1, nepochs) * 2):
        labels = _nearest_centroids(x, centroids, 1)[:, 0]
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, x)
        counts = np.bincount(labels, minlength=k)
        empty = counts == 0
        if empty.any():  # re-seed empty clusters on random rows
            sums[empty] = x[rng.choice(n, size=int(empty.sum()), replace=False)]
        centroids = _normalize(sums)
    seconds = time.perf_counter() - t0
    return ClusterResult(labels=labels, centroids=centroids, backend="numpy", seconds=seconds)


def _run_sklearn(x: np.ndarray, k: int, seed: int, nepochs: int) -> ClusterResult:
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as exc:
        raise BackendUnavailable("scikit-learn is not installed") from exc
    t0 = time.perf_counter()
    km = MiniBatchKMeans(
        n_clusters=k, random_state=seed, n_init=1, max_iter=max(1, nepochs) * 20, batch_size=min(4096, x.shape[0])
    )
    labels = km.fit_predict(x)
    seconds = time.perf_counter() - t0
    return ClusterResult(
        labels=labels.astype(np.int64),
        centroids=_normalize(km.cluster_centers_),
        backend="sklearn",
        seconds=seconds,
    )


_RUNNERS = {"gpu": _run_gpu, "cpu": _run_cpu, "numpy": _run_numpy, "sklearn": _run_sklearn}


def resolve_backend(backend: str) -> str:
    """The concrete backend ``"auto"`` would use here (others are returned unchanged)."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    if backend != "auto":
        return backend
    try:
        _import_emeans_module()
    except BackendUnavailable:
        return "numpy"
    return "gpu" if gpu_available() else "cpu"


def cluster(
    x: np.ndarray,
    k: int,
    *,
    backend: str = "auto",
    seed: int = 1234,
    nepochs: int = 3,
) -> ClusterResult:
    """Cluster rows of ``x`` (normalized here) into ``k`` clusters.

    ``k`` is clamped to ``[1, n]``. With ``k == 1`` no library is called.
    """
    x = _normalize(x)
    n = x.shape[0]
    k = int(max(1, min(k, n)))
    if k == 1:
        return ClusterResult(
            labels=np.zeros(n, dtype=np.int64),
            centroids=_normalize(x.mean(axis=0, keepdims=True)),
            backend="trivial",
        )
    concrete = resolve_backend(backend)
    if concrete == "gpu" and backend == "auto":
        try:
            return _run_gpu(x, k, seed, nepochs)
        except Exception as exc:  # GPU path failed at run time: fall back, but say so
            result = _run_cpu(x, k, seed, nepochs)
            result.detail["gpu_fallback_reason"] = f"{type(exc).__name__}: {exc}"
            return result
    return _RUNNERS[concrete](x, k, seed, nepochs)


def _nearest_centroids(x: np.ndarray, centroids: np.ndarray, m: int, chunk: int = 8192) -> np.ndarray:
    """Indices of the ``m`` most similar centroids per row, best first (chunked)."""
    k = centroids.shape[0]
    m = min(m, k)
    out = np.empty((x.shape[0], m), dtype=np.int64)
    for start in range(0, x.shape[0], chunk):
        sims = x[start : start + chunk] @ centroids.T
        if m == 1:
            out[start : start + chunk, 0] = sims.argmax(axis=1)
            continue
        part = np.argpartition(-sims, m - 1, axis=1)[:, :m]
        order = np.take_along_axis(sims, part, axis=1).argsort(axis=1)[:, ::-1]
        out[start : start + chunk] = np.take_along_axis(part, order, axis=1)
    return out


def _nearest_centroids_torch(x: np.ndarray, centroids: np.ndarray, m: int) -> np.ndarray:
    """The m nearest centroids of each row, on the GPU, scored in float16.

    This only chooses which clusters a row is compared with; the pairs are
    then verified exactly in float32, so half precision is safe here. It is
    7x faster than float32 at 500k x 50k and picks the same nearest centroid
    (and the same 3 nearest for 99.95 % of rows; the rest are near-ties).
    For small m, repeated argmax is faster than topk on ROCm.
    """
    import torch

    c = torch.from_numpy(centroids).to("cuda", torch.float16)
    out = torch.empty((x.shape[0], m), dtype=torch.int64, device="cuda")
    step = max(1024, int(1e9 // (2 * centroids.shape[0])))  # ~1 GB of float16 scores per chunk
    for start in range(0, x.shape[0], step):
        scores = torch.from_numpy(x[start : start + step]).to("cuda", torch.float16) @ c.T
        if m <= 4:
            for j in range(m):
                best = scores.argmax(dim=1)
                out[start : start + step, j] = best
                scores.scatter_(1, best[:, None], float("-inf"))
        else:
            out[start : start + step] = torch.topk(scores, m, dim=1).indices
    return out.cpu().numpy()


def _nearest_centroids_faiss(x: np.ndarray, centroids: np.ndarray, m: int) -> np.ndarray:
    import faiss

    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(centroids)
    _, idx = index.search(x, m)
    return idx.astype(np.int64)


def nearest_centroids(x: np.ndarray, centroids: np.ndarray, m: int, device: str = "auto") -> np.ndarray:
    """``m`` nearest centroids per row by inner product, best first.

    ``device="gpu"`` uses torch on the GPU; ``"cpu"`` uses Faiss when it is
    installed, else numpy; ``"auto"`` picks the GPU when one is visible.
    """
    x = _normalize(x)
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    m = min(m, centroids.shape[0])
    if device == "gpu" or (device == "auto" and gpu_available()):
        return _nearest_centroids_torch(x, centroids, m)
    try:
        return _nearest_centroids_faiss(x, centroids, m)
    except ImportError:
        return _nearest_centroids(x, centroids, m)
