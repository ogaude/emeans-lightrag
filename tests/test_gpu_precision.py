"""The torch similarity path stays float32-exact when the host enables TF32 / bf16.

Reduced precision is emulated by rounding the inputs' mantissas before the
product, with torch on the CPU, so these tests need torch but no GPU.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from emeans_lightrag import entity_dedup as ed  # noqa: E402
from emeans_lightrag._backend import ClusterResult, cluster, nearest_centroids  # noqa: E402
from emeans_lightrag.entity_dedup import (  # noqa: E402
    DedupConfig,
    _cluster_lists,
    _GpuSims,
    _reduced_fp32_matmul,
    _scan_blocks,
    _verify_blocks,
    blocked_pairs,
)

THRESHOLD = 0.95

# (add, mask) on the float32 bit pattern: keep 10 (TF32) or 7 (bf16) mantissa bits.
ROUNDINGS = {
    "tf32-nearest": (0x1000, 0x1FFF),
    "tf32-truncate": (0, 0x1FFF),
    "bf16-nearest": (0x8000, 0xFFFF),
}


def rounded(t, add, mask):
    bits = t.contiguous().view(torch.int32)
    return ((bits + add) & ~mask).view(torch.float32)


class Emulated(_GpuSims):
    def __init__(self, x, threshold, rounding, verify):
        super().__init__(x, threshold, device="cpu", verify=verify)
        self.add, self.mask = ROUNDINGS[rounding]

    def _bmm(self, a, b):
        return torch.bmm(rounded(a, self.add, self.mask), rounded(b, self.add, self.mask).transpose(1, 2))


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
    res = cluster(x, k, backend="numpy", seed=0)
    probes = nearest_centroids(x, res.centroids, 3, device="cpu")
    home, visitors = _cluster_lists(res.labels, probes, k)
    visits = np.concatenate([res.labels.reshape(-1, 1), probes], axis=1).astype(np.int64)
    return x, res.labels, home, visitors, visits


def scan_state(s):
    return s.n_pairs, s.comparisons, s.roots.tolist(), s.best.tolist()


@pytest.mark.parametrize("rounding", list(ROUNDINGS))
def test_verify_mode_matches_float32(rounding):
    x, labels, home, visitors, visits = data()
    want_pairs, want_cmp = _verify_blocks(x, home, visitors, THRESHOLD, None)
    want_scan = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits)
    assert len(want_pairs) > 100

    gs = Emulated(x, THRESHOLD, rounding, verify=True)
    got_pairs, got_cmp = _verify_blocks(x, home, visitors, THRESHOLD, None, device=gs)
    assert [(i, j) for i, j, _ in got_pairs] == [(i, j) for i, j, _ in want_pairs]
    assert np.allclose([s for *_, s in got_pairs], [s for *_, s in want_pairs], atol=1e-6)
    assert got_cmp == want_cmp

    got_scan = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=gs)
    assert scan_state(got_scan) == scan_state(want_scan)
    assert np.allclose(got_scan.row_max, want_scan.row_max, atol=1e-6)
    assert np.allclose(got_scan.row_min, want_scan.row_min, atol=1e-6)


@pytest.mark.parametrize("rounding", list(ROUNDINGS))
def test_without_verify_the_emulation_loses_pairs(rounding):
    """The check above is not vacuous: without the recomputation the emulated product differs."""
    x, labels, home, visitors, visits = data()
    want, _ = _verify_blocks(x, home, visitors, THRESHOLD, None)
    got, _ = _verify_blocks(x, home, visitors, THRESHOLD, None, device=Emulated(x, THRESHOLD, rounding, False))
    assert {(i, j) for i, j, _ in got} != {(i, j) for i, j, _ in want}


def test_per_tile_upload_gives_the_same_result(monkeypatch):
    x, labels, home, visitors, visits = data()
    whole = _GpuSims(x, THRESHOLD, device="cpu", verify=False)
    monkeypatch.setattr(_GpuSims, "whole_bytes", 0)
    tiled = _GpuSims(x, THRESHOLD, device="cpu", verify=False)
    assert whole.whole is not None and tiled.whole is None
    a = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=whole)
    b = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=tiled)
    assert scan_state(a) == scan_state(b)
    assert np.array_equal(a.row_max, b.row_max) and np.array_equal(a.row_min, b.row_min)


@pytest.fixture
def restore_precision():
    yield
    torch.set_float32_matmul_precision("highest")  # resets the legacy flags, then the new ones
    torch.backends.cuda.matmul.fp32_precision = "none"
    torch.backends.fp32_precision = "none"


@pytest.mark.parametrize("setting", ["legacy-high", "legacy-medium", "allow_tf32", "new-tf32", "new-global-tf32"])
def test_reduced_precision_is_detected(setting, restore_precision):
    assert not _reduced_fp32_matmul(torch)
    if setting == "legacy-high":
        torch.set_float32_matmul_precision("high")
    elif setting == "legacy-medium":
        torch.set_float32_matmul_precision("medium")
    elif setting == "allow_tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
    elif setting == "new-tf32":
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    else:
        torch.backends.fp32_precision = "tf32"
    assert _reduced_fp32_matmul(torch)


def test_gpu_failure_falls_back_to_cpu(monkeypatch):
    """A GPU error during the pair check warns once and gives the CPU result."""
    x, labels, *_ = data()
    cfg = DedupConfig(threshold=THRESHOLD, k=30)
    res = cluster(x, 30, backend="numpy", seed=0)
    want = blocked_pairs(x, None, cfg, clustering=res)

    def boom(*args, **kwargs):
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr(ed, "_WARNED", set())
    monkeypatch.setattr(ed, "gpu_available", lambda: True)
    monkeypatch.setattr(ed, "nearest_centroids", lambda x, c, m, device="auto": nearest_centroids(x, c, m, "cpu"))
    monkeypatch.setattr(_GpuSims, "__init__", boom)
    fake_gpu = ClusterResult(res.labels, res.centroids, "gpu")
    for all_pairs in (True, False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = blocked_pairs(x, None, cfg, clustering=fake_gpu, all_pairs=all_pairs)
        assert got.pairs == blocked_pairs(x, None, cfg, clustering=res, all_pairs=all_pairs).pairs
        assert len([w for w in caught if "redone on the CPU" in str(w.message)]) == (1 if all_pairs else 0)
    assert want.pairs == blocked_pairs(x, None, cfg, clustering=fake_gpu).pairs


@pytest.mark.gpu
@pytest.mark.skipif(not ed.gpu_available(), reason="needs a GPU")
def test_real_gpu_under_reduced_precision(monkeypatch, restore_precision):
    """On the device: the host asks for TF32, the plan warns and still equals the CPU one."""
    x, labels, home, visitors, visits = data()
    want = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits)
    monkeypatch.setattr(ed, "_WARNED", set())
    torch.set_float32_matmul_precision("high")
    with pytest.warns(RuntimeWarning, match="reduced precision"):
        gs = _GpuSims(x, THRESHOLD)
    assert gs.verify
    got = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=gs)
    assert scan_state(got) == scan_state(want)
    assert np.allclose(got.row_max, want.row_max, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not ed.gpu_available(), reason="needs a GPU")
def test_real_gpu_per_tile_upload(monkeypatch):
    x, labels, home, visitors, visits = data()
    whole = _GpuSims(x, THRESHOLD)
    monkeypatch.setattr(_GpuSims, "whole_bytes", 0)
    tiled = _GpuSims(x, THRESHOLD)
    assert whole.whole is not None and tiled.whole is None
    a = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=whole)
    b = _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=tiled)
    assert scan_state(a) == scan_state(b)


def test_verify_skips_padding_and_self_pairs(monkeypatch):
    """Only real pairs near the threshold are recomputed: padding reads row 0 and would score 1.0."""
    x, labels, home, visitors, visits = data()
    counted = []
    real_einsum = np.einsum

    def counting(spec, *ops, **kw):
        counted.append(ops[0].shape[0])
        return real_einsum(spec, *ops, **kw)

    monkeypatch.setattr(ed.np, "einsum", counting)
    gs = Emulated(x, THRESHOLD, "bf16-nearest", verify=True)
    _verify_blocks(x, home, visitors, THRESHOLD, None, device=gs)
    _scan_blocks(x, home, visitors, THRESHOLD, None, labels, visits, device=gs)
    # 1,200 planted pairs in [0.93, 0.97]; random pairs sit near 0. Each pair is met at most twice
    # per call (once in each row's home cluster), so two calls recompute at most 4 cells per pair.
    assert 0 < sum(counted) <= 4 * 1200
