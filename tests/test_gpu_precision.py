"""The pair check stays float32-exact on a GPU whose host enables TF32 / bf16, and survives a GPU failure.

The similarities come from ``emeans_core.BlockSimilarities``, which has its own
tests; these cover how the entity search uses it. The RX 9060 XT ignores TF32
requests, so the error itself is emulated by rounding the product's inputs.
"""

from __future__ import annotations

import logging

import emeans_core
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from emeans_lightrag import entity_dedup as ed  # noqa: E402
from emeans_lightrag._backend import ClusterResult, cluster, nearest_centroids  # noqa: E402
from emeans_lightrag.entity_dedup import (  # noqa: E402
    DedupConfig,
    _cluster_lists,
    _verify_blocks,
    blocked_pairs,
)

THRESHOLD = 0.95
needs_gpu = pytest.mark.skipif(not ed.gpu_available(), reason="needs a GPU")

# (add, mask) on the float32 bit pattern: keep 10 (TF32) or 7 (bf16) mantissa bits.
ROUNDINGS = {
    "tf32-nearest": (0x1000, 0x1FFF),
    "tf32-truncate": (0, 0x1FFF),
    "bf16-nearest": (0x8000, 0xFFFF),
}


def rounded(t, add, mask):
    bits = t.contiguous().view(torch.int32)
    return ((bits + add) & ~mask).view(torch.float32)


def data(n=3000, d=256, n_pairs=1200, seed=0):
    """Random unit rows plus planted pairs, half with cosines in [0.93, 0.97], half in [0.949, 0.951].

    No cosine lies within 1e-5 of the threshold: far above the float32 differences
    between BLAS libraries (~1e-7), well below the TF32 error at d = 256 (~3e-5).
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cos = np.concatenate([rng.uniform(0.93, 0.97, n_pairs // 2), rng.uniform(0.949, 0.951, n_pairs - n_pairs // 2)])
    cos = np.where(np.abs(cos - THRESHOLD) < 1e-5, cos + 2e-5, cos)
    for p, c in enumerate(cos):
        a, r = x[2 * p], rng.normal(size=d)
        r -= (r @ a) * a
        x[2 * p + 1] = c * a + np.sqrt(1 - c * c) * r / np.linalg.norm(r)
    x = x.astype(np.float32)
    k = 30
    res = cluster(x, k, backend="cpu", seed=0)
    probes = nearest_centroids(x, res.centroids, 3, device="cpu")
    home, visitors = _cluster_lists(res.labels, probes, k)
    visits = np.concatenate([res.labels.reshape(-1, 1), probes], axis=1).astype(np.int64)
    return x, res.labels, home, visitors, visits


@pytest.fixture
def restore_precision():
    emeans_core.reset_backend_cache()  # forget which one-time warnings were logged
    yield
    torch.set_float32_matmul_precision("highest")  # resets the legacy flags, then the new ones
    torch.backends.cuda.matmul.fp32_precision = "none"
    torch.backends.fp32_precision = "none"


def round_products(monkeypatch, rounding):
    add, mask = ROUNDINGS[rounding]
    bmm = torch.bmm
    monkeypatch.setattr(torch, "bmm", lambda a, b: bmm(rounded(a, add, mask), rounded(b, add, mask)))


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("rounding", list(ROUNDINGS))
def test_reduced_precision_gives_the_float32_pairs(rounding, monkeypatch, restore_precision, caplog):
    x, labels, home, visitors, visits = data()
    want_pairs, want_cmp = _verify_blocks(x, home, visitors, THRESHOLD, None)
    assert len(want_pairs) > 100
    round_products(monkeypatch, rounding)

    # Not vacuous: at the default setting nothing is recomputed and the rounded products differ.
    raw, _ = _verify_blocks(x, home, visitors, THRESHOLD, None, device="gpu")
    assert {p[:2] for p in raw} != {p[:2] for p in want_pairs}

    torch.set_float32_matmul_precision("high")
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        got_pairs, got_cmp = _verify_blocks(x, home, visitors, THRESHOLD, None, device="gpu")
    assert sum("reduced precision" in r.getMessage() for r in caplog.records) == 1
    assert [p[:2] for p in got_pairs] == [p[:2] for p in want_pairs] and got_cmp == want_cmp
    assert np.allclose([s for *_, s in got_pairs], [s for *_, s in want_pairs], atol=1e-6)


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("precision", ["highest", "high"])
def test_streamed_search_gpu_equals_cpu(precision, restore_precision):
    """``connected_pairs`` on the GPU (float16 neighbor choice) gives the CPU's groups and pairs."""
    x, labels, *_ = data()
    res = cluster(x, 30, backend="cpu", seed=0)
    cfg = DedupConfig(threshold=THRESHOLD, k=30)
    want = blocked_pairs(x, None, cfg, clustering=res, all_pairs=False)
    torch.set_float32_matmul_precision(precision)
    got = blocked_pairs(x, None, cfg, clustering=ClusterResult(res.labels, res.centroids, "gpu"), all_pairs=False)
    assert want.n_pairs > 100 and got.n_pairs == want.n_pairs
    assert np.array_equal(got.components, want.components)
    assert [p[:2] for p in got.pairs] == [p[:2] for p in want.pairs]
    assert np.allclose(got.row_max, want.row_max, atol=1e-6)
    assert np.allclose(got.row_min, want.row_min, atol=1e-6)


def test_gpu_failure_falls_back_to_cpu(monkeypatch, caplog):
    """A GPU error during the pair check warns once and gives the CPU result."""
    x, *_ = data()
    cfg = DedupConfig(threshold=THRESHOLD, k=30)
    res = cluster(x, 30, backend="cpu", seed=0)
    real = emeans_core.BlockSimilarities
    real_connected = emeans_core.connected_pairs

    def boom(x, threshold, *, device="cpu", **kwargs):
        if device != "cpu":
            raise RuntimeError("HIP out of memory")
        return real(x, threshold, device=device, **kwargs)

    def boom_connected(x, threshold, *, device="cpu", **kwargs):
        if device != "cpu":
            raise RuntimeError("HIP out of memory")
        return real_connected(x, threshold, device=device, **kwargs)

    emeans_core.reset_backend_cache()
    monkeypatch.setattr(ed, "gpu_available", lambda: True)
    monkeypatch.setattr(ed, "nearest_centroids", lambda x, c, m, device="auto": nearest_centroids(x, c, m, "cpu"))
    monkeypatch.setattr(emeans_core, "BlockSimilarities", boom)
    monkeypatch.setattr(emeans_core, "connected_pairs", boom_connected)
    fake_gpu = ClusterResult(res.labels, res.centroids, "gpu")
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        for all_pairs in (True, False):
            got = blocked_pairs(x, None, cfg, clustering=fake_gpu, all_pairs=all_pairs)
            want = blocked_pairs(x, None, cfg, clustering=res, all_pairs=all_pairs)
            assert got.pairs == want.pairs and len(want.pairs) > 100
    assert sum("redone on the CPU" in r.getMessage() for r in caplog.records) == 1
