"""GPU path (local only): skipped unless torch sees a GPU and e-means is installed."""

from __future__ import annotations

import numpy as np
import pytest

from emeans_lightrag._backend import gpu_available, resolve_backend
from emeans_lightrag.entity_dedup import DedupConfig, blocked_pairs, exhaustive_pairs

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu_available(), reason="torch with a visible GPU is required"),
]


def test_gpu_backend_trains_and_finds_planted_pairs():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    base = rng.normal(size=(20_000, 64)).astype(np.float32)
    dupes = base[:500] + 0.05 * rng.normal(size=(500, 64)).astype(np.float32)
    x = np.vstack([base, dupes])
    cfg = DedupConfig(threshold=0.95, cluster_size=50, neighbor_clusters=2, backend="gpu")
    search = blocked_pairs(x, None, cfg)
    assert search.clustering.backend == "gpu"
    assert search.clustering.detail["assignment_backend"]  # e.g. "triton" on gfx1200
    truth = {(i, j) for i, j, _ in exhaustive_pairs(x, None, 0.95)}
    found = {(i, j) for i, j, _ in search.pairs}
    assert found <= truth and len(found & truth) / len(truth) >= 0.95


def test_auto_prefers_gpu():
    assert resolve_backend("auto") == "gpu"
