"""Blocking, grouping and plan serialization on synthetic vectors (no LightRAG)."""

from __future__ import annotations

import numpy as np
import pytest

from emeans_lightrag._backend import cluster, resolve_backend
from emeans_lightrag.entity_dedup import (
    DedupConfig,
    DedupPlan,
    EntityRecord,
    blocked_pairs,
    blocking_recall,
    build_groups,
    choose_target,
    exhaustive_pairs,
    plan_from_vectors,
)


def planted(n_base=400, d=32, n_dupes=60, noise=0.05, seed=0):
    """Random unit vectors plus ``n_dupes`` noisy copies of the first rows."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_base, d)).astype(np.float32)
    dupes = base[:n_dupes] + noise * rng.normal(size=(n_dupes, d)).astype(np.float32)
    x = np.vstack([base, dupes])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    truth = {(i, n_base + i) for i in range(n_dupes)}
    return x, truth


@pytest.mark.parametrize("backend", ["cpu", "sklearn"])
def test_cluster_backends_label_every_row(backend):
    x, _ = planted()
    res = cluster(x, 8, backend=backend)
    assert res.labels.shape == (x.shape[0],)
    assert res.centroids.shape == (8, x.shape[1])
    assert res.labels.min() >= 0 and res.labels.max() < 8
    assert res.backend == backend


def test_cluster_k_is_clamped_and_trivial():
    x, _ = planted(n_base=5, n_dupes=0)
    assert cluster(x, 1).backend == "trivial"
    assert cluster(x, 50, backend="cpu").centroids.shape[0] == 5


def test_resolve_backend_rejects_unknown():
    with pytest.raises(ValueError):
        resolve_backend("tpu")


@pytest.mark.parametrize("backend", ["cpu"])
def test_blocked_search_finds_planted_pairs(backend):
    x, truth = planted()
    cfg = DedupConfig(threshold=0.95, cluster_size=20, neighbor_clusters=2, backend=backend)
    found = {(i, j) for i, j, _ in blocked_pairs(x, None, cfg).pairs}
    exact = {(i, j) for i, j, _ in exhaustive_pairs(x, None, 0.95)}
    assert truth <= exact
    assert found <= exact  # blocking never invents a pair
    assert len(found & truth) / len(truth) >= 0.95


def test_neighbor_clusters_do_not_lower_recall():
    x, _ = planted(noise=0.15, seed=3)
    base = DedupConfig(threshold=0.9, cluster_size=10, backend="cpu")
    clustering = cluster(x, base.resolve_k(x.shape[0]), backend="cpu")
    recalls = [
        blocking_recall(
            x,
            None,
            DedupConfig(**{**base.__dict__, "neighbor_clusters": nb}),
            sample_size=10_000,
            clustering=clustering,
        ).recall
        for nb in (0, 1, 3)
    ]
    assert recalls == sorted(recalls)
    assert recalls[-1] == pytest.approx(1.0)


def test_cross_type_pairs_are_dropped_unless_allowed():
    x = np.array([[1.0, 0.0], [0.999, 0.04]], dtype=np.float32)
    cfg = DedupConfig(threshold=0.9, k=1)
    assert blocked_pairs(x, ["A", "B"], cfg).pairs == []
    cfg.cross_type = True
    assert len(blocked_pairs(x, ["A", "B"], cfg).pairs) == 1


def test_target_is_most_referenced_then_shortest():
    recs = [EntityRecord("OpenAI Inc", "ORG", 5), EntityRecord("Open AI", "ORG", 5), EntityRecord("OpenAI", "ORG", 1)]
    assert choose_target(recs).name == "Open AI"
    recs[2].chunk_count = 9
    assert choose_target(recs).name == "OpenAI"


def test_groups_union_and_review_flag():
    recs = [EntityRecord(f"e{i}", "T", 1) for i in range(5)]
    pairs = [(0, 1, 0.95), (1, 2, 0.93), (3, 4, 0.99)]
    groups = build_groups(recs, pairs, max_group_size=2)
    by_size = {g.size: g for g in groups}
    assert by_size[3].needs_review and not by_size[2].needs_review
    assert by_size[3].target == "e0" and by_size[3].sources == ["e1", "e2"]
    assert by_size[3].min_similarity == pytest.approx(0.93)


def test_plan_json_roundtrip(tmp_path):
    x, _ = planted(n_base=50, n_dupes=10)
    recs = [EntityRecord(f"name {i}", "T", i % 3) for i in range(x.shape[0])]
    plan = plan_from_vectors(recs, x, DedupConfig(threshold=0.95, cluster_size=10, backend="cpu"))
    assert plan.n_merges == 10
    plan.write_json(tmp_path / "p.json")
    plan.write_csv(tmp_path / "p.csv")
    again = DedupPlan.read_json(tmp_path / "p.json")
    assert [g.group_id for g in again.groups] == [g.group_id for g in plan.groups]
    assert again.groups[0].pairs == plan.groups[0].pairs
    assert len((tmp_path / "p.csv").read_text().splitlines()) == 1 + plan.n_merges


@pytest.mark.parametrize("dim", [3, 768, 4096])
@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e15])
def test_both_searches_take_the_normalized_rows(dim, scale):
    """emeans-core rejects rows given as unit-norm that are not: ours pass at any dimension and scale,
    all-zero rows included, and both searches then find the same pairs."""
    rng = np.random.default_rng(dim)
    x = rng.normal(size=(400, dim)).astype(np.float32)
    x[200:300] = x[:100] + 1e-3 * rng.normal(size=(100, dim)).astype(np.float32)
    x *= np.float32(scale)
    x[[7, 350]] = 0
    cfg = DedupConfig(threshold=0.99, k=20, backend="cpu", max_group_size=400)
    res = cluster(x, 20, backend="cpu")
    every = blocked_pairs(x, None, cfg, clustering=res)
    groups = blocked_pairs(x, None, cfg, clustering=res, all_pairs=False)
    assert len(every.pairs) >= 90 and not {7, 350} & {i for p in every.pairs for i in p[:2]}
    assert [p[:2] for p in groups.pairs] == [p[:2] for p in every.pairs]
