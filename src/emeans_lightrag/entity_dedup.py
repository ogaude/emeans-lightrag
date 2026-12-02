"""Find and merge near-duplicate entities in a LightRAG knowledge graph.

LightRAG merges extracted entities only when their normalized names are equal,
so spelling variants ("OpenAI" / "Open AI" / "OpenAI Inc.") stay separate
nodes. This module proposes merge groups from the entity embeddings that the
entity vector storage already holds, and applies them through
``LightRAG.amerge_entities``.

Pipeline:

1. **Collect** every entity name from the graph storage (``iter_labels`` when
   the backend has it, else ``get_all_labels``), its type and chunk count from
   the graph / chunk-tracking storage, and its vector from the entity vector
   storage (``get_vectors_by_ids`` on ``"ent-" + md5(name)``). Entities without
   a stored vector are reported and skipped.
2. **Block** with e-means: cluster the unit-norm vectors into ``k`` clusters
   (default ``n / cluster_size``). Each entity is compared only with entities
   whose home cluster is its own or one of its ``neighbor_clusters`` nearest
   other clusters, which catches pairs that straddle a cluster boundary.
3. **Verify** each candidate pair with the exact cosine similarity against
   ``threshold``. Pairs across entity types are dropped unless ``cross_type``.
4. **Group** with union-find. The target of each group is the member with the
   most chunk references, then the shortest name, then the first name in sort
   order. Groups larger than ``max_group_size`` are reported with
   ``needs_review`` and not applied: single-linkage chains can join entities
   that are not similar to each other.
5. **Apply** (opt-in) group by group with ``rag.amerge_entities``, appending
   one JSON line per group to a log; a rerun with the same log skips the
   groups already done, so an interrupted run resumes.

The plan is read-only. Only :func:`apply_plan` writes, and it writes through
the public merge API, inside LightRAG's admin write gate.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._backend import ClusterResult, _normalize, cluster, gpu_available, nearest_centroids

GRAPH_FIELD_SEP = "<SEP>"


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass
class DedupConfig:
    threshold: float = 0.95
    """Minimum cosine similarity for a pair to be merged."""
    cluster_size: int = 10
    """Target average cluster size; ``k = ceil(n / cluster_size)`` unless ``k`` is set."""
    k: int | None = None
    """Number of e-means clusters. Overrides ``cluster_size``."""
    neighbor_clusters: int = 2
    """Also compare each entity with entities of its N nearest other clusters."""
    cross_type: bool = False
    """Allow merges across different ``entity_type`` values."""
    max_group_size: int = 10
    """Groups above this size are flagged ``needs_review`` and not applied."""
    backend: str = "auto"
    """Clustering backend: auto, gpu, cpu, numpy or sklearn (see ``_backend``)."""
    vectors: str = "names"
    """``"names"``: embed each entity name with the rag's embedding function (default).
    ``"stored"``: reuse the entity vectors LightRAG stored, which embed name AND
    description; entities that share a description (relation endpoints, whose
    description is copied from the relation) then look near-identical."""
    embed_batch_size: int = 128
    seed: int = 1234
    nepochs: int = 3
    """e-means epochs. 2-3 epochs match k-means run to convergence (benchmarks/bench_epochs.py)."""

    def resolve_k(self, n: int) -> int:
        if n <= 0:
            return 1
        if self.k is not None:
            return max(1, min(int(self.k), n))
        return max(1, min(n, math.ceil(n / max(1, self.cluster_size))))


@dataclass
class EntityRecord:
    name: str
    entity_type: str
    chunk_count: int
    description: str = ""


@dataclass
class MergeGroup:
    group_id: str
    target: str
    sources: list[str]
    entity_type: str
    size: int
    min_similarity: float
    max_similarity: float
    needs_review: bool
    pairs: list[tuple[str, str, float]] = field(default_factory=list)


@dataclass
class DedupPlan:
    config: DedupConfig
    n_entities: int
    n_without_vector: int
    k: int
    cluster_backend: str
    cluster_detail: dict[str, Any]
    n_comparisons: int
    n_pairs: int
    groups: list[MergeGroup]
    timings: dict[str, float]
    without_vector: list[str] = field(default_factory=list)

    @property
    def n_merges(self) -> int:
        return sum(len(g.sources) for g in self.groups if not g.needs_review)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["n_merges"] = self.n_merges
        data["n_groups"] = len(self.groups)
        data["n_groups_needs_review"] = sum(g.needs_review for g in self.groups)
        return data

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def write_csv(self, path: str | Path) -> None:
        """One row per source -> target, with the best similarity to any group member."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["group_id", "target", "source", "entity_type", "similarity", "group_size", "needs_review"])
            for g in self.groups:
                best: dict[str, float] = {}
                for a, b, s in g.pairs:
                    for name in (a, b):
                        best[name] = max(best.get(name, -1.0), s)
                for src in g.sources:
                    writer.writerow(
                        [g.group_id, g.target, src, g.entity_type, f"{best.get(src, 0.0):.4f}", g.size, g.needs_review]
                    )

    @classmethod
    def read_json(cls, path: str | Path) -> DedupPlan:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        groups = [MergeGroup(**{**g, "pairs": [tuple(p) for p in g["pairs"]]}) for g in data["groups"]]
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in data.items() if k in known and k not in ("config", "groups")}
        return cls(config=DedupConfig(**data["config"]), groups=groups, **kwargs)


# --------------------------------------------------------------------------- #
# 1. Collect
# --------------------------------------------------------------------------- #


def entity_vector_id(name: str) -> str:
    """The entity vector id LightRAG writes: ``"ent-" + md5(name)``."""
    return "ent-" + hashlib.md5(name.encode("utf-8")).hexdigest()


async def _all_labels(graph, batch_size: int) -> list[str]:
    iter_labels = getattr(graph, "iter_labels", None)
    if iter_labels is not None:
        try:
            labels: list[str] = []
            async for batch in iter_labels(batch_size):
                labels.extend(batch)
            return labels
        except Exception as exc:  # StorageCapabilityError on backends without it
            if type(exc).__name__ != "StorageCapabilityError":
                raise
    return list(await graph.get_all_labels())


def _chunk_count(node: dict[str, Any] | None, tracked: dict[str, Any] | None) -> int:
    if tracked and isinstance(tracked.get("chunk_ids"), list):
        return len(tracked["chunk_ids"])
    raw = (node or {}).get("source_id") or ""
    return len([c for c in str(raw).split(GRAPH_FIELD_SEP) if c])


async def collect_entities(
    rag, batch_size: int = 1000, fetch_vectors: bool = True
) -> tuple[list[EntityRecord], np.ndarray, list[str]]:
    """Every entity, its stored vectors (float32), and the names without a stored vector.

    Works on any storage combination: it only uses ``iter_labels`` /
    ``get_all_labels``, ``get_nodes_batch``, ``entity_chunks.get_by_ids`` and
    ``get_vectors_by_ids``. With ``fetch_vectors=False`` the vector storage is not
    read, every entity is returned and the matrix is empty.
    """
    graph = rag.chunk_entity_relation_graph
    labels = sorted(set(await _all_labels(graph, batch_size)))
    tracking = getattr(rag, "entity_chunks", None)

    records: list[EntityRecord] = []
    vectors: list[np.ndarray] = []
    missing: list[str] = []
    for start in range(0, len(labels), batch_size):
        names = labels[start : start + batch_size]
        nodes = await graph.get_nodes_batch(names)
        tracked_rows: list[Any] = [None] * len(names)
        if tracking is not None:
            try:
                tracked_rows = list(await tracking.get_by_ids(names))
            except Exception:
                tracked_rows = [None] * len(names)
        ids = [entity_vector_id(n) for n in names]
        vecs = await rag.entities_vdb.get_vectors_by_ids(ids) if fetch_vectors else {}
        for name, vid, tracked in zip(names, ids, tracked_rows, strict=True):
            if fetch_vectors:
                vec = vecs.get(vid)
                if vec is None or len(vec) == 0:
                    missing.append(name)
                    continue
                vectors.append(np.asarray(vec, dtype=np.float32))
            node = nodes.get(name) or {}
            records.append(
                EntityRecord(
                    name=name,
                    entity_type=str(node.get("entity_type") or "UNKNOWN"),
                    chunk_count=_chunk_count(node, tracked if isinstance(tracked, dict) else None),
                    description=str(node.get("description") or "")[:200],
                )
            )
    mat = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
    return records, mat, missing


async def embed_names(
    embedding_func, names: Sequence[str], batch_size: int = 128, cache_path: str | Path | None = None
) -> np.ndarray:
    """Embeddings of the entity names alone, optionally cached in an ``.npz`` file.

    The cache is keyed by the name text, so it stays valid when entities are
    added or merged; delete it when the embedding model changes.
    """
    cache: dict[str, np.ndarray] = {}
    if cache_path and Path(cache_path).exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cache = dict(zip(data["names"].tolist(), data["vectors"], strict=True))
    todo = [n for n in dict.fromkeys(names) if n not in cache]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        out = np.asarray(await embedding_func(batch), dtype=np.float32).reshape(len(batch), -1)
        cache.update(zip(batch, out, strict=True))
    if cache_path and todo:
        keys = list(cache)
        np.savez(cache_path, names=np.asarray(keys), vectors=np.vstack([cache[k] for k in keys]))
    return np.vstack([cache[n] for n in names]) if names else np.zeros((0, 0), dtype=np.float32)


# --------------------------------------------------------------------------- #
# 2-3. Block and verify
# --------------------------------------------------------------------------- #


@dataclass
class PairSearch:
    pairs: list[tuple[int, int, float]]  # i < j
    n_comparisons: int
    clustering: ClusterResult | None
    k: int


def _type_codes(types: Sequence[str] | None, n: int) -> np.ndarray | None:
    if types is None:
        return None
    _, codes = np.unique(np.asarray(types, dtype=object).astype(str), return_inverse=True)
    return codes.reshape(n)


def blocked_pairs(
    vectors: np.ndarray,
    types: Sequence[str] | None,
    config: DedupConfig,
    clustering: ClusterResult | None = None,
) -> PairSearch:
    """Candidate pairs above ``config.threshold`` found through e-means blocking.

    Entity ``i`` is compared with every entity ``j`` whose home cluster is
    ``i``'s home cluster or one of ``i``'s ``neighbor_clusters`` nearest other
    clusters. ``clustering`` can be passed to reuse one clustering across
    several thresholds.
    """
    x = _normalize(vectors)
    n = x.shape[0]
    k = config.resolve_k(n)
    if n < 2:
        return PairSearch([], 0, None, k)
    if clustering is None:
        clustering = cluster(x, k, backend=config.backend, seed=config.seed, nepochs=config.nepochs)
    labels = clustering.labels
    k = clustering.centroids.shape[0]
    codes = None if config.cross_type else _type_codes(types, n)

    m = min(k, 1 + max(0, config.neighbor_clusters))
    probes = (
        nearest_centroids(x, clustering.centroids, m, device="gpu" if clustering.backend == "gpu" else "cpu")
        if m > 1
        else labels.reshape(-1, 1)
    )
    home, visitors = _cluster_lists(labels, probes, k)
    device = "gpu" if clustering.backend == "gpu" and gpu_available() else "cpu"
    pairs, comparisons = _verify_blocks(x, home, visitors, config.threshold, codes, device=device)
    return PairSearch(pairs, comparisons, clustering, k)


def _cluster_lists(labels: np.ndarray, probes: np.ndarray, k: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Members of each cluster, and the rows that visit it (members included)."""
    n = labels.shape[0]
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(k + 1))
    home = [order[bounds[c] : bounds[c + 1]] for c in range(k)]
    # Row i "visits" cluster c: unique (cluster, row) keys sorted by cluster, then split.
    cand = np.concatenate([labels.reshape(-1, 1), probes], axis=1).astype(np.int64)
    keys = np.unique(cand.ravel() * n + np.repeat(np.arange(n, dtype=np.int64), cand.shape[1]))
    key_cluster, key_row = keys // n, keys % n
    vb = np.searchsorted(key_cluster, np.arange(k + 1))
    visitors = [key_row[vb[c] : vb[c + 1]] for c in range(k)]
    return home, visitors


def _pad(lists: Sequence[np.ndarray], width: int) -> np.ndarray:
    out = np.full((len(lists), width), -1, dtype=np.int64)
    for b, a in enumerate(lists):
        out[b, : a.size] = a
    return out


def _verify_blocks(
    x: np.ndarray,
    home: Sequence[np.ndarray],
    visitors: Sequence[np.ndarray],
    threshold: float,
    codes: np.ndarray | None,
    device: str = "cpu",
    max_elements: int = 1 << 27,
) -> tuple[list[tuple[int, int, float]], int]:
    """Exact cosine of every (visitor, member) pair of every cluster, batched.

    Clusters are sorted by size and processed in groups padded to a common
    shape, so each group is one batched matrix product (torch on the GPU,
    numpy on the CPU) instead of one small product per cluster. Returns the
    pairs ``i < j`` above ``threshold`` (same type unless ``codes`` is None)
    and the number of similarities computed (padding excluded).
    """
    n = x.shape[0]
    # Split clusters too big for one block (e.g. k = 1) into visitor chunks.
    blocks_h: list[np.ndarray] = []
    blocks_v: list[np.ndarray] = []
    for h, v in zip(home, visitors, strict=True):
        step = max(1, min(max_elements // max(1, h.size), max_elements // (x.shape[1] * 2)))
        for s0 in range(0, max(1, v.size), step):
            blocks_h.append(h)
            blocks_v.append(v[s0 : s0 + step])
    home, visitors = blocks_h, blocks_v
    sizes = [(h.size, v.size) for h, v in zip(home, visitors, strict=True)]
    live = [c for c, (h, v) in enumerate(sizes) if h and v]
    comparisons = int(sum(sizes[c][0] * sizes[c][1] for c in live))
    live.sort(key=lambda c: (sizes[c][1], sizes[c][0]))

    torch = None
    if device == "gpu":
        import torch

        xt = torch.from_numpy(np.ascontiguousarray(x)).to("cuda")
    d = x.shape[1]
    found_keys: list[np.ndarray] = []
    found_sims: list[np.ndarray] = []
    start = 0
    while start < len(live):
        # Grow the group while the padded block (and its gathered vectors) fit the budget.
        end = start + 1
        vmax, hmax = sizes[live[start]][1], sizes[live[start]][0]
        while end < len(live):
            v2, h2 = max(vmax, sizes[live[end]][1]), max(hmax, sizes[live[end]][0])
            b = end - start + 1
            if b * v2 * h2 > max_elements or b * (v2 + h2) * d > max_elements:
                break
            vmax, hmax, end = v2, h2, end + 1
        group = live[start:end]
        start = end
        vi = _pad([visitors[c] for c in group], vmax)  # (B, V)
        hi = _pad([home[c] for c in group], hmax)  # (B, H)
        if torch is not None:
            vt, ht = torch.from_numpy(vi).to("cuda"), torch.from_numpy(hi).to("cuda")
            sims = torch.bmm(xt[vt.clamp(min=0)], xt[ht.clamp(min=0)].transpose(1, 2))
            hit = (sims >= threshold) & (vt >= 0).unsqueeze(2) & (ht >= 0).unsqueeze(1)
            b_idx, r, col = (t.cpu().numpy() for t in torch.nonzero(hit, as_tuple=True))
            vals = sims[hit].float().cpu().numpy()
        else:
            sims = np.matmul(x[np.maximum(vi, 0)], x[np.maximum(hi, 0)].transpose(0, 2, 1))
            hit = (sims >= threshold) & (vi >= 0)[:, :, None] & (hi >= 0)[:, None, :]
            b_idx, r, col = np.nonzero(hit)
            vals = sims[b_idx, r, col]
        i, j = vi[b_idx, r], hi[b_idx, col]
        keep = i != j
        if codes is not None:
            keep &= codes[i] == codes[j]
        i, j, vals = i[keep], j[keep], vals[keep]
        found_keys.append(np.minimum(i, j) * n + np.maximum(i, j))
        found_sims.append(vals.astype(np.float64))

    if not found_keys:
        return [], comparisons
    keys = np.concatenate(found_keys)
    sims_all = np.concatenate(found_sims)
    keys, first = np.unique(keys, return_index=True)  # a pair met in two clusters is kept once
    return [(int(a), int(b), float(s)) for a, b, s in zip(keys // n, keys % n, sims_all[first], strict=True)], (
        comparisons
    )


def exhaustive_pairs(
    vectors: np.ndarray,
    types: Sequence[str] | None,
    threshold: float,
    cross_type: bool = False,
    rows: Iterable[int] | None = None,
    chunk: int = 2048,
) -> list[tuple[int, int, float]]:
    """All pairs above ``threshold`` (brute force, chunked).

    With ``rows`` only pairs touching those rows are returned: that is the
    sampled ground truth :func:`blocking_recall` uses.
    """
    x = _normalize(vectors)
    n = x.shape[0]
    codes = None if cross_type else _type_codes(types, n)
    query = np.arange(n) if rows is None else np.asarray(sorted(set(rows)), dtype=np.int64)
    found: dict[tuple[int, int], float] = {}
    for start in range(0, query.size, chunk):
        q = query[start : start + chunk]
        sims = x[q] @ x.T
        rr, cc = np.nonzero(sims >= threshold)
        for r, j in zip(rr.tolist(), cc.tolist(), strict=True):
            i = int(q[r])
            if i == j or (codes is not None and codes[i] != codes[j]):
                continue
            key = (i, j) if i < j else (j, i)
            found[key] = float(sims[r, j])
    return [(i, j, s) for (i, j), s in sorted(found.items())]


@dataclass
class RecallResult:
    k: int
    neighbor_clusters: int
    threshold: float
    sample_size: int
    true_pairs: int
    found_pairs: int
    recall: float
    comparisons: int
    comparison_fraction: float  # comparisons / (n*(n-1)/2)... counted as ordered visitor x home products
    cluster_seconds: float
    backend: str


def blocking_recall(
    vectors: np.ndarray,
    types: Sequence[str] | None,
    config: DedupConfig,
    sample_size: int = 2000,
    seed: int = 0,
    clustering: ClusterResult | None = None,
) -> RecallResult:
    """Recall of the blocking step against exhaustive search, on a row sample.

    Ground truth is every pair above the threshold that touches one of
    ``sample_size`` random rows (exact search over all rows). Recall is the
    share of those pairs the blocked search also finds.
    """
    n = vectors.shape[0]
    rng = np.random.default_rng(seed)
    sample = np.arange(n) if sample_size >= n else rng.choice(n, size=sample_size, replace=False)
    truth = exhaustive_pairs(vectors, types, config.threshold, config.cross_type, rows=sample)
    search = blocked_pairs(vectors, types, config, clustering=clustering)
    found = {(i, j) for i, j, _ in search.pairs}
    hit = sum(1 for i, j, _ in truth if (i, j) in found)
    total = n * (n - 1) / 2 or 1
    return RecallResult(
        k=search.k,
        neighbor_clusters=config.neighbor_clusters,
        threshold=config.threshold,
        sample_size=int(sample.size),
        true_pairs=len(truth),
        found_pairs=hit,
        recall=(hit / len(truth)) if truth else 1.0,
        comparisons=search.n_comparisons,
        comparison_fraction=search.n_comparisons / total,
        cluster_seconds=search.clustering.seconds if search.clustering else 0.0,
        backend=search.clustering.backend if search.clustering else "none",
    )


# --------------------------------------------------------------------------- #
# 4. Group
# --------------------------------------------------------------------------- #


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def choose_target(members: Sequence[EntityRecord]) -> EntityRecord:
    """Most chunk references, then shortest name, then first in sort order."""
    return min(members, key=lambda r: (-r.chunk_count, len(r.name), r.name))


def group_id_for(target: str, sources: Iterable[str]) -> str:
    payload = json.dumps([target, sorted(sources)], ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def build_groups(
    records: Sequence[EntityRecord],
    pairs: Sequence[tuple[int, int, float]],
    max_group_size: int = 10,
) -> list[MergeGroup]:
    uf = _UnionFind(len(records))
    for i, j, _ in pairs:
        uf.union(i, j)
    by_root: dict[int, list[int]] = {}
    for i, j, _ in pairs:
        for a in (i, j):
            by_root.setdefault(uf.find(a), [])
    for idx in range(len(records)):
        root = uf.find(idx)
        if root in by_root:
            by_root[root].append(idx)
    pairs_by_root: dict[int, list[tuple[int, int, float]]] = {}
    for p in pairs:
        pairs_by_root.setdefault(uf.find(p[0]), []).append(p)

    groups: list[MergeGroup] = []
    for root, idxs in by_root.items():
        members = [records[i] for i in idxs]
        target = choose_target(members)
        sources = sorted(r.name for r in members if r.name != target.name)
        gpairs = pairs_by_root[root]
        sims = [s for _, _, s in gpairs]
        types = sorted({r.entity_type for r in members})
        groups.append(
            MergeGroup(
                group_id=group_id_for(target.name, sources),
                target=target.name,
                sources=sources,
                entity_type=types[0] if len(types) == 1 else "|".join(types),
                size=len(members),
                min_similarity=round(min(sims), 6),
                max_similarity=round(max(sims), 6),
                needs_review=len(members) > max_group_size,
                pairs=[(records[i].name, records[j].name, round(s, 6)) for i, j, s in gpairs],
            )
        )
    groups.sort(key=lambda g: (-g.size, g.target))
    return groups


# --------------------------------------------------------------------------- #
# Plan / apply
# --------------------------------------------------------------------------- #


async def plan_dedup(
    rag,
    config: DedupConfig | None = None,
    name_cache: str | Path | None = None,
    name_embedding_func=None,
) -> DedupPlan:
    """Read-only: collect, block, verify and group. Never writes to ``rag``.

    With ``config.vectors == "names"`` (default) every entity name is embedded
    once with ``name_embedding_func`` (default ``rag.embedding_func``; any
    dimension), cached in ``name_cache`` when given.
    """
    config = config or DedupConfig()
    if config.vectors not in ("names", "stored"):
        raise ValueError(f"vectors must be 'names' or 'stored', got {config.vectors!r}")
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    by_name = config.vectors == "names"
    records, vectors, missing = await collect_entities(rag, fetch_vectors=not by_name)
    timings["collect"] = time.perf_counter() - t0
    if by_name:
        t1 = time.perf_counter()
        embedder = name_embedding_func or rag.embedding_func
        vectors = await embed_names(embedder, [r.name for r in records], config.embed_batch_size, name_cache)
        timings["embed_names"] = time.perf_counter() - t1
    plan = plan_from_vectors(records, vectors, config)
    plan.timings = {**timings, **plan.timings}
    plan.n_without_vector = len(missing)
    plan.without_vector = missing
    return plan


def plan_from_vectors(records: Sequence[EntityRecord], vectors: np.ndarray, config: DedupConfig) -> DedupPlan:
    """The pure part of :func:`plan_dedup`, usable without a LightRAG instance."""
    t0 = time.perf_counter()
    search = blocked_pairs(vectors, [r.entity_type for r in records], config)
    t1 = time.perf_counter()
    groups = build_groups(records, search.pairs, config.max_group_size)
    t2 = time.perf_counter()
    clustering = search.clustering
    return DedupPlan(
        config=config,
        n_entities=len(records),
        n_without_vector=0,
        k=search.k,
        cluster_backend=clustering.backend if clustering else "none",
        cluster_detail=dict(clustering.detail) if clustering else {},
        n_comparisons=search.n_comparisons,
        n_pairs=len(search.pairs),
        groups=groups,
        timings={
            "cluster": clustering.seconds if clustering else 0.0,
            "block_and_verify": t1 - t0,
            "group": t2 - t1,
        },
    )


def read_done_groups(log_path: str | Path) -> set[str]:
    done: set[str] = set()
    path = Path(log_path)
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut by a crash: the group is retried
        if entry.get("status") in ("done", "skipped"):
            done.add(entry["group_id"])
    return done


async def apply_plan(
    rag,
    plan: DedupPlan,
    log_path: str | Path,
    *,
    include_needs_review: bool = False,
    stop_on_error: bool = False,
) -> dict[str, int]:
    """Merge every group with ``rag.amerge_entities``, logging one JSON line per group.

    Resumable: groups whose ``group_id`` the log already records as ``done``
    or ``skipped`` are not touched again. Before each merge the sources are
    re-checked against the graph: a source that no longer exists (merged in an
    earlier, interrupted run, or deleted since the plan) is dropped from the
    call, and a group with no source left is logged ``skipped``.
    """
    done = read_done_groups(log_path)
    graph = rag.chunk_entity_relation_graph
    counts = {"done": 0, "skipped": 0, "failed": 0, "already_done": 0, "needs_review": 0}
    with open(log_path, "a", encoding="utf-8") as log:

        def write(entry: dict[str, Any]) -> None:
            entry["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
            log.flush()

        for g in plan.groups:
            if g.group_id in done:
                counts["already_done"] += 1
                continue
            if g.needs_review and not include_needs_review:
                counts["needs_review"] += 1
                continue
            present = [s for s in g.sources if await graph.has_node(s)]
            if not present:
                write(
                    {
                        "group_id": g.group_id,
                        "target": g.target,
                        "sources": g.sources,
                        "status": "skipped",
                        "reason": "no source entity left in the graph",
                    }
                )
                counts["skipped"] += 1
                continue
            try:
                await rag.amerge_entities(source_entities=present, target_entity=g.target)
            except Exception as exc:
                write(
                    {
                        "group_id": g.group_id,
                        "target": g.target,
                        "sources": present,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                counts["failed"] += 1
                if stop_on_error:
                    raise
                continue
            write({"group_id": g.group_id, "target": g.target, "sources": present, "status": "done"})
            counts["done"] += 1
    return counts
