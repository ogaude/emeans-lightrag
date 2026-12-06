"""Clustering backends, on top of emeans-core.

Every backend answers the same question: given unit-norm float32 rows, return
one cluster label per row and the cluster centroids. The callers only use the
clustering as a *blocking* step (which rows are compared with which), so the
exact clustering quality matters only through the recall that
``entity_dedup.blocking_recall`` measures.

Importing this module imports neither torch nor faiss.

- ``"gpu"``: ``Emeans`` from ``emeans_rocm`` (AMD ROCm and NVIDIA) or from
  ``faiss.contrib.e_means`` (NVIDIA), on a torch device that is a GPU. Called
  directly: ``emeans_core.fit`` labels the rows in a separate float32 pass, which
  blocking does not need (candidate pairs are verified exactly afterwards).
- ``"cpu"``: ``emeans_core.fit`` on the CPU.
- ``"auto"``: ``"gpu"`` when a GPU is visible, else ``"cpu"``.
- ``"sklearn"`` (``MiniBatchKMeans``): benchmark baseline, never picked by ``"auto"``.
"""

from __future__ import annotations

import importlib
import os
import time
from dataclasses import dataclass, field
from typing import Any

import emeans_core
import numpy as np

BACKENDS = ("auto", "gpu", "cpu", "sklearn")


@dataclass
class ClusterResult:
    labels: np.ndarray  # (n,) int64
    centroids: np.ndarray  # (k, d) float32, unit norm when spherical
    backend: str  # the backend that ran: gpu / cpu / sklearn / trivial
    detail: dict[str, Any] = field(default_factory=dict)  # library, assignment backend, ...
    seconds: float = 0.0


class BackendUnavailable(RuntimeError):
    """The requested backend cannot run on this machine."""


def _gpu_engine():
    """The module providing the GPU ``Emeans``: the ROCm port first, then faiss's copy."""
    try:
        return importlib.import_module("emeans_rocm"), "emeans_rocm"
    except ImportError:
        return importlib.import_module("faiss.contrib.e_means"), "faiss.contrib.e_means"


def gpu_available() -> bool:
    """True when torch is installed and sees a usable GPU (ROCm or CUDA)."""
    if os.environ.get("EMEANS_LIGHTRAG_DISABLE_GPU"):
        return False
    return bool(emeans_core.backend_info()["gpu_available"])


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def _run_gpu(x: np.ndarray, k: int, seed: int, nepochs: int) -> ClusterResult:
    if not gpu_available():
        raise BackendUnavailable("torch with a visible GPU is required for the gpu backend")
    import torch

    module, module_name = _gpu_engine()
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


def _run_cpu(x: np.ndarray, k: int, seed: int, nepochs: int | None) -> ClusterResult:
    init = "auto" if nepochs is None else "sample"
    t0 = time.perf_counter()
    out = emeans_core.fit(x, k, spherical=True, device="cpu", init=init, nepochs=nepochs, seed=seed)
    return ClusterResult(
        labels=out.labels,
        centroids=out.centroids,
        backend="cpu",
        detail={"library": out.info["engine"]},
        seconds=time.perf_counter() - t0,
    )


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


_RUNNERS = {"gpu": _run_gpu, "cpu": _run_cpu, "sklearn": _run_sklearn}


def resolve_backend(backend: str) -> str:
    """The concrete backend ``"auto"`` would use here (others are returned unchanged)."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    if backend != "auto":
        return backend
    return "gpu" if gpu_available() else "cpu"


def cluster(
    x: np.ndarray,
    k: int,
    *,
    backend: str = "auto",
    seed: int = 1234,
    nepochs: int | None = 3,
) -> ClusterResult:
    """Cluster rows of ``x`` (normalized here) into ``k`` clusters.

    ``k`` is clamped to ``[1, n]``. With ``k == 1`` no library is called.
    ``nepochs=None`` uses emeans-core's defaults on the CPU (k-means++ and 20
    epochs on small inputs), and 3 epochs on the other backends.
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
    if concrete != "cpu" and nepochs is None:
        nepochs = 3
    if concrete == "gpu" and backend == "auto":
        try:
            return _run_gpu(x, k, seed, nepochs)
        except Exception as exc:  # GPU path failed at run time: fall back, but say so
            result = _run_cpu(x, k, seed, nepochs)
            result.detail["gpu_fallback_reason"] = f"{type(exc).__name__}: {exc}"
            return result
    return _RUNNERS[concrete](x, k, seed, nepochs)


def nearest_centroids(x: np.ndarray, centroids: np.ndarray, m: int, device: str = "auto") -> np.ndarray:
    """``m`` nearest centroids per row by inner product, best first.

    On the GPU the scores are float16: this only chooses which clusters a row is
    compared with, and the pairs are then verified in float32.
    """
    if device == "gpu" or (device == "auto" and gpu_available()):
        return emeans_core.nearest_centroids(x, centroids, m, device="gpu", precision="fp16")
    return emeans_core.nearest_centroids(x, centroids, m, device="cpu")
