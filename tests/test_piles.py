"""Linear-memory pair search: same groups and counts as the all-pairs path, no quadratic pair list on piles."""

from __future__ import annotations

import json
import tracemalloc

import numpy as np
import pytest

from emeans_lightrag._backend import cluster, gpu_available
from emeans_lightrag.entity_dedup import (
    DedupConfig,
    DedupPlan,
    EntityRecord,
    _UnionFind,
    blocked_pairs,
    build_groups,
    plan_from_vectors,
)


def make(seed: int, pile: bool):
    rng = np.random.default_rng(seed)
    n, d = 600, 32
    centres = rng.normal(size=(n // 6, d))
    x = centres[rng.integers(0, len(centres), n)] + 0.15 * rng.normal(size=(n, d))
    if pile:
        x[:200] = x[0] + 0.01 * rng.normal(size=(200, d))
    x = x.astype(np.float32)
    types = [str(t) for t in rng.integers(0, 2, n)]
    cfg = DedupConfig(threshold=0.9, cluster_size=12, neighbor_clusters=2, max_group_size=6, backend="cpu", seed=seed)
    # Keep the threshold away from every similarity: an FP32 dot product can differ by an ulp
    # between product shapes, which flips a pair sitting exactly on the threshold.
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    sims = (xn @ xn.T)[np.triu_indices(n, 1)]
    while np.abs(sims - cfg.threshold).min() < 1e-5:
        cfg.threshold += 3e-5
    recs = [EntityRecord(f"e{i:04d}", types[i], int(rng.integers(0, 4))) for i in range(n)]
    return x, types, cfg, recs


def _best(pairs):
    out: dict[str, float] = {}
    for a, b, s in pairs:
        for name in (a, b):
            out[name] = max(out.get(name, -1.0), s)
    return out


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("pile", [False, True])
def test_plan_equals_all_pairs_path(seed, pile):
    x, types, cfg, recs = make(seed, pile)
    plan = plan_from_vectors(recs, x, cfg)
    old = blocked_pairs(x, types, cfg)  # every pair, same clustering (same seed)
    old_groups = build_groups(recs, old.pairs, cfg.max_group_size)
    assert plan.n_pairs == len(old.pairs) > 0
    assert [(g.target, g.sources, g.needs_review) for g in plan.groups] == [
        (g.target, g.sources, g.needs_review) for g in old_groups
    ]
    for g, o in zip(plan.groups, old_groups, strict=True):
        assert g.min_similarity == pytest.approx(o.min_similarity, abs=2e-6)
        assert g.max_similarity == pytest.approx(o.max_similarity, abs=2e-6)
        assert g.pairs_complete == (g.size <= cfg.max_group_size)
        if g.pairs_complete:
            assert [p[:2] for p in g.pairs] == [p[:2] for p in o.pairs]
        else:  # each member's most similar pair: the CSV's best similarity is unchanged
            assert len(g.pairs) <= g.size
            new_best, old_best = _best(g.pairs), _best(o.pairs)
            assert set(new_best) == set(old_best)
            assert all(new_best[k] == pytest.approx(v, abs=2e-6) for k, v in old_best.items())


@pytest.mark.parametrize("pile", [False, True])
def test_components_match_all_pairs(pile):
    """Same clustering: the streamed search finds the pairs, groups and bounds of the all-pairs path."""
    x, types, cfg, _ = make(3, pile=pile)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    n = xn.shape[0]
    res = cluster(xn, cfg.resolve_k(n), backend="cpu", seed=0)
    full = blocked_pairs(x, types, cfg, clustering=res)
    scan = blocked_pairs(x, types, cfg, clustering=res, all_pairs=False)
    assert scan.n_pairs == len(full.pairs) > 0
    uf = _UnionFind(n)
    for i, j, _ in full.pairs:
        uf.union(i, j)
    assert np.array_equal(scan.components, [uf.find(i) for i in range(n)])  # lowest row of each group
    hi = np.full(n, -np.inf)
    lo = np.full(n, np.inf)
    for i, j, s in full.pairs:
        hi[[i, j]] = np.maximum(hi[[i, j]], s)
        lo[[i, j]] = np.minimum(lo[[i, j]], s)
    assert np.allclose(scan.row_max, hi, atol=2e-6) and np.allclose(scan.row_min, lo, atol=2e-6)


def test_pile_memory_is_linear():
    """A pile of 3,000 near-identical entities: about 4.5M pairs, but only one listed per member."""
    rng = np.random.default_rng(0)
    n, m, d = 6000, 3000, 64
    x = rng.normal(size=(n, d)).astype(np.float32)
    x[:m] = x[0] + 0.01 * rng.normal(size=(m, d)).astype(np.float32)
    recs = [EntityRecord(f"e{i}", "T", 1) for i in range(n)]
    cfg = DedupConfig(threshold=0.95, cluster_size=10, k=4, neighbor_clusters=1, backend="cpu")
    tracemalloc.start()
    plan = plan_from_vectors(recs, x, cfg)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    big = plan.groups[0]
    assert big.size == m and big.needs_review and not big.pairs_complete
    assert len(big.pairs) <= m
    assert plan.n_pairs >= m * (m - 1) // 2  # every pile pair is counted
    assert peak < 400 * 2**20, f"peak {peak / 2**20:.0f} MB"


def test_json_keeps_pairs_complete_and_reads_old_plans(tmp_path):
    x, _, cfg, recs = make(1, pile=True)
    plan = plan_from_vectors(recs, x, cfg)
    assert any(not g.pairs_complete for g in plan.groups)
    plan.write_json(tmp_path / "p.json")
    again = DedupPlan.read_json(tmp_path / "p.json")
    assert [g.pairs_complete for g in again.groups] == [g.pairs_complete for g in plan.groups]
    data = json.loads((tmp_path / "p.json").read_text())
    for g in data["groups"]:
        del g["pairs_complete"]  # a plan written before the field existed
    (tmp_path / "old.json").write_text(json.dumps(data))
    assert all(g.pairs_complete for g in DedupPlan.read_json(tmp_path / "old.json").groups)


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="needs a GPU")
@pytest.mark.parametrize("seed", range(3))
def test_gpu_plan_equals_all_pairs_path(seed):
    x, types, cfg, recs = make(seed, pile=True)
    cfg.backend = "gpu"
    plan = plan_from_vectors(recs, x, cfg)
    old = blocked_pairs(x, types, cfg)
    old_groups = build_groups(recs, old.pairs, cfg.max_group_size)
    assert plan.n_pairs == len(old.pairs)
    assert [(g.target, g.sources) for g in plan.groups] == [(g.target, g.sources) for g in old_groups]
