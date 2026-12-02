"""The batched verification must find exactly what the per-cluster loop found."""

from __future__ import annotations

import numpy as np
import pytest

from emeans_lightrag._backend import cluster, gpu_available, nearest_centroids
from emeans_lightrag.entity_dedup import DedupConfig, _cluster_lists, _verify_blocks, blocked_pairs


def reference_loop(x, home, visitors, threshold, codes):
    """The original implementation: one small product per cluster."""
    found, comparisons = {}, 0
    for h, v in zip(home, visitors, strict=True):
        if h.size == 0 or v.size == 0:
            continue
        sims = x[v] @ x[h].T
        comparisons += sims.size
        for r, c in zip(*np.nonzero(sims >= threshold), strict=True):
            i, j = int(v[r]), int(h[c])
            if i == j or (codes is not None and codes[i] != codes[j]):
                continue
            found[(min(i, j), max(i, j))] = float(sims[r, c])
    return sorted(found), comparisons


def data(n=3000, d=64, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n // 30, d))
    x = centres[rng.integers(0, len(centres), n)] + 0.35 * rng.normal(size=(n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


@pytest.mark.parametrize("k", [1, 7, 300])
@pytest.mark.parametrize("neighbors", [0, 2])
@pytest.mark.parametrize("typed", [False, True])
def test_batched_equals_loop_cpu(k, neighbors, typed):
    x = data()
    codes = np.random.default_rng(1).integers(0, 3, x.shape[0]) if typed else None
    res = cluster(x, k, backend="numpy", seed=0)
    m = min(k, 1 + neighbors)
    probes = nearest_centroids(x, res.centroids, m, device="cpu") if m > 1 else res.labels.reshape(-1, 1)
    home, visitors = _cluster_lists(res.labels, probes, k)
    want, want_cmp = reference_loop(x, home, visitors, 0.8, codes)
    # A tiny budget forces many groups and the oversized-cluster split.
    for budget in (1 << 27, 50_000):
        got, cmp = _verify_blocks(x, home, visitors, 0.8, codes, device="cpu", max_elements=budget)
        assert [(i, j) for i, j, _ in got] == want
        assert cmp == want_cmp
    assert len(want) > 0


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
def test_batched_gpu_matches_cpu():
    x = data(n=6000)
    res = cluster(x, 600, backend="numpy", seed=0)
    probes = nearest_centroids(x, res.centroids, 3, device="cpu")
    home, visitors = _cluster_lists(res.labels, probes, 600)
    cpu, _ = _verify_blocks(x, home, visitors, 0.8, None, device="cpu")
    gpu, _ = _verify_blocks(x, home, visitors, 0.8, None, device="gpu")
    # Different BLAS can flip a pair sitting exactly on the threshold, nothing else.
    diff = {(i, j) for i, j, _ in cpu} ^ {(i, j) for i, j, _ in gpu}
    assert all(abs(float(x[i] @ x[j]) - 0.8) < 1e-5 for i, j in diff)


def test_blocked_pairs_sorted_and_unique():
    x = data()
    search = blocked_pairs(x, None, DedupConfig(threshold=0.8, cluster_size=10, backend="numpy"))
    keys = [(i, j) for i, j, _ in search.pairs]
    assert keys == sorted(set(keys)) and all(i < j for i, j in keys)
