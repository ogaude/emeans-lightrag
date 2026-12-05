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
   that are not similar to each other. Steps 3-4 stream the verified pairs into
   the union-find instead of storing them, so memory stays linear in the number
   of entities even for piles of near-identical names; a ``needs_review`` group
   lists each member's most similar pair rather than every pair.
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
import warnings
from collections.abc import Iterable, Iterator, Sequence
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
    """Every verified pair of the group when ``pairs_complete``. Groups above
    ``max_group_size`` (``needs_review``) list each member's most similar pair
    instead, so a pile of near-identical entities does not store a quadratic
    number of pairs; their min/max similarity still cover every pair."""
    pairs_complete: bool = True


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
    n_pairs: int = -1
    """Pairs above the threshold found by blocking (``len(pairs)`` with ``all_pairs``)."""
    components: np.ndarray | None = None
    """Without ``all_pairs``: union-find root of every row (the row itself when unpaired)."""
    row_min: np.ndarray | None = None
    """Without ``all_pairs``: lowest pair similarity of every row (``+inf`` when unpaired)."""
    row_max: np.ndarray | None = None
    """Without ``all_pairs``: highest pair similarity of every row (``-inf`` when unpaired)."""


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
    all_pairs: bool = True,
) -> PairSearch:
    """Candidate pairs above ``config.threshold`` found through e-means blocking.

    Entity ``i`` is compared with every entity ``j`` whose home cluster is
    ``i``'s home cluster or one of ``i``'s ``neighbor_clusters`` nearest other
    clusters. ``clustering`` can be passed to reuse one clustering across
    several thresholds.

    With ``all_pairs`` (default) every pair is returned. Without it, memory stays
    linear in the number of entities: the search keeps connected components and
    per-row similarity bounds instead of pairs, and ``pairs`` holds every pair of
    the components up to ``config.max_group_size`` members plus each member's
    most similar pair for larger components (``n_pairs`` still counts them all).
    A pile of m near-identical entities otherwise stores about m²/2 pairs.
    """
    x = _normalize(vectors)
    n = x.shape[0]
    k = config.resolve_k(n)
    if n < 2:
        empty = None if all_pairs else np.arange(n, dtype=np.int64)
        return PairSearch(
            [],
            0,
            None,
            k,
            0,
            empty,
            None if all_pairs else np.full(n, np.inf, np.float32),
            None if all_pairs else np.full(n, -np.inf, np.float32),
        )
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
    visits = np.concatenate([labels.reshape(-1, 1), probes], axis=1).astype(np.int64)

    def search(device: str) -> PairSearch:
        if all_pairs:
            pairs, comparisons = _verify_blocks(x, home, visitors, config.threshold, codes, device=device)
            return PairSearch(pairs, comparisons, clustering, k, len(pairs))
        scan = _scan_blocks(x, home, visitors, config.threshold, codes, labels, visits, device=device)
        pairs = _listed_pairs(x, scan, config.threshold, codes, labels, visits, config.max_group_size)
        return PairSearch(pairs, scan.comparisons, clustering, k, scan.n_pairs, scan.roots, scan.row_min, scan.row_max)

    if clustering.backend == "gpu" and gpu_available():
        try:
            return search("gpu")
        except Exception as exc:  # out of memory, driver error...: the CPU gives the same pairs
            _warn_once("gpu-pairs", f"GPU pair check failed ({type(exc).__name__}: {exc}); redone on the CPU.")
    return search("cpu")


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


_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _reduced_fp32_matmul(torch) -> bool:
    """True when torch may run float32 matrix products in TF32 or bf16.

    The host process sets this (``torch.set_float32_matmul_precision("high")``,
    ``allow_tf32``, ``fp32_precision = "tf32"``); it applies to our products too.
    A setting that cannot be read counts as reduced.
    """
    try:
        matmul = torch.backends.cuda.matmul
        new = getattr(matmul, "fp32_precision", None)  # torch >= 2.9
        if new is not None and new not in ("ieee", "none"):
            return True
        return torch.get_float32_matmul_precision() != "highest" or bool(matmul.allow_tf32)
    except Exception:  # torch raises when the legacy and the new APIs were mixed
        return True


class _GpuSims:
    """Batched cosine similarities on a torch device, float32-exact near the threshold.

    The vectors go to the device whole when they take at most ``whole_bytes`` or
    ``vram_share`` of the free device memory, else each block uploads only the
    rows it uses. When the host process lets
    float32 products run in TF32 or bf16 (about 1e-3 and 8e-3 error on unit
    vectors), every similarity the device puts at ``threshold - margin`` or
    above is recomputed in float64 on the CPU, so the pairs found, their
    similarities and the per-row bounds are those of a float32 product.
    """

    whole_bytes = 64 << 20
    vram_share = 0.25
    margin = 2e-2
    _recompute_rows = 1 << 14

    def __init__(self, x: np.ndarray, threshold: float, device: str = "cuda", verify: bool | None = None) -> None:
        import torch

        self.torch = torch
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.threshold = threshold
        self.device = torch.device(device)
        self.whole = torch.from_numpy(self.x).to(self.device) if self._fits_whole() else None
        self.verify = _reduced_fp32_matmul(torch) if verify is None else verify
        if self.verify and verify is None:
            _warn_once(
                "reduced-precision",
                "torch runs float32 matrix products in reduced precision (TF32/bf16) in this process; "
                "entity similarities near the threshold are recomputed in full precision on the CPU. "
                'torch.set_float32_matmul_precision("highest") avoids the extra work.',
            )

    def _fits_whole(self) -> bool:
        if self.x.nbytes <= self.whole_bytes:
            return True
        if self.device.type != "cuda" or self.whole_bytes <= 0:
            return False
        try:
            free, _ = self.torch.cuda.mem_get_info(self.device)
        except Exception:
            return False
        return self.x.nbytes <= free * self.vram_share

    def rows(self, idx: np.ndarray):
        """The vectors of ``idx`` (non-negative, any shape) on the device."""
        torch = self.torch
        if self.whole is not None:
            return self.whole[torch.from_numpy(idx).to(self.device)]
        uniq, inv = np.unique(idx, return_inverse=True)
        part = torch.from_numpy(self.x[uniq]).to(self.device)
        return part[torch.from_numpy(inv.reshape(idx.shape)).to(self.device)]

    def _bmm(self, a, b):
        return self.torch.bmm(a, b.transpose(1, 2))

    def sims(self, vi: np.ndarray, hi: np.ndarray):
        """``sims[b, r, c] = x[vi[b, r]] . x[hi[b, c]]`` on the device.

        Padding (index -1) reads row 0; those cells and the self-pairs are left
        unverified, callers mask them out.
        """
        vc, hc = np.maximum(vi, 0), np.maximum(hi, 0)
        sims = self._bmm(self.rows(vc), self.rows(hc))
        if self.verify:
            torch = self.torch
            vt, ht = torch.from_numpy(vi).to(self.device), torch.from_numpy(hi).to(self.device)
            real = (vt >= 0)[:, :, None] & (ht >= 0)[:, None, :] & (vt[:, :, None] != ht[:, None, :])
            near = torch.nonzero((sims >= self.threshold - self.margin) & real, as_tuple=True)
            vi, hi = vc, hc
            b, r, c = (t.cpu().numpy() for t in near)
            exact = np.empty(b.size, dtype=np.float32)
            for s in range(0, b.size, self._recompute_rows):
                e = slice(s, s + self._recompute_rows)
                exact[e] = np.einsum("ij,ij->i", self.x[vi[b[e], r[e]]], self.x[hi[b[e], c[e]]], dtype=np.float64)
            sims[near] = torch.from_numpy(exact).to(self.device, sims.dtype)
        return sims


def _sims_engine(x: np.ndarray, threshold: float, device: str | _GpuSims) -> _GpuSims | None:
    if isinstance(device, _GpuSims):
        return device
    return _GpuSims(x, threshold) if device == "gpu" else None


def _verify_blocks(
    x: np.ndarray,
    home: Sequence[np.ndarray],
    visitors: Sequence[np.ndarray],
    threshold: float,
    codes: np.ndarray | None,
    device: str | _GpuSims = "cpu",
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
    comparisons, groups = _padded_groups(home, visitors, x.shape[1], max_elements)

    gs = _sims_engine(x, threshold, device)
    found_keys: list[np.ndarray] = []
    found_sims: list[np.ndarray] = []
    for vi, hi in groups:
        if gs is not None:
            torch = gs.torch
            vt, ht = torch.from_numpy(vi).to(gs.device), torch.from_numpy(hi).to(gs.device)
            sims = gs.sims(vi, hi)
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


def _padded_groups(
    home: Sequence[np.ndarray], visitors: Sequence[np.ndarray], d: int, max_elements: int
) -> tuple[int, Iterator[tuple[np.ndarray, np.ndarray]]]:
    """The comparison count, and the (visitors, home) blocks padded with -1, grouped by shape.

    Clusters are sorted by size and packed into groups padded to a common shape
    while the padded block (and its gathered vectors) fit ``max_elements``.
    Clusters too big for one block (e.g. k = 1) are split into visitor chunks.
    """
    blocks_h: list[np.ndarray] = []
    blocks_v: list[np.ndarray] = []
    for h, v in zip(home, visitors, strict=True):
        step = max(1, min(max_elements // max(1, h.size), max_elements // (d * 2)))
        for s0 in range(0, max(1, v.size), step):
            blocks_h.append(h)
            blocks_v.append(v[s0 : s0 + step])
    sizes = [(h.size, v.size) for h, v in zip(blocks_h, blocks_v, strict=True)]
    live = [c for c, (h, v) in enumerate(sizes) if h and v]
    comparisons = int(sum(sizes[c][0] * sizes[c][1] for c in live))
    live.sort(key=lambda c: (sizes[c][1], sizes[c][0]))

    def groups() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        start = 0
        while start < len(live):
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
            yield _pad([blocks_v[c] for c in group], vmax), _pad([blocks_h[c] for c in group], hmax)

    return comparisons, groups()


class _Forest:
    """Union-find over row indices, merged in vectorised batches of edges."""

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, idx: np.ndarray) -> np.ndarray:
        root = self.parent[idx]
        while True:
            up = self.parent[root]
            if np.array_equal(up, root):
                break
            root = up
        self.parent[idx] = root  # path compression for the rows asked about
        return root

    def union(self, a: np.ndarray, b: np.ndarray) -> None:
        while a.size:
            ra, rb = self.find(a), self.find(b)
            differ = ra != rb
            if not differ.any():
                return
            a, b, ra, rb = a[differ], b[differ], ra[differ], rb[differ]
            # Every root hooks under the smallest root it shares an edge with; repeat until stable.
            np.minimum.at(self.parent, np.maximum(ra, rb), np.minimum(ra, rb))


@dataclass
class _Scan:
    roots: np.ndarray  # component root of every row (the row itself when unpaired)
    row_min: np.ndarray  # lowest pair similarity of every row, +inf when unpaired
    row_max: np.ndarray  # highest pair similarity of every row, -inf when unpaired
    best: np.ndarray  # the partner of row_max, -1 when unpaired
    n_pairs: int
    comparisons: int


_SCAN_CHUNK = 1 << 22
"""Similarities per chunk in :func:`_scan_blocks`: bounds the edge and index arrays of one step."""


def _keep_best(row_max: np.ndarray, best: np.ndarray, rows: np.ndarray, vals: np.ndarray, partners: np.ndarray) -> None:
    """Raise ``row_max`` / ``best`` with candidate (row, similarity, partner) triples.

    Higher similarity wins, then the lower partner index, whatever the order the
    candidates arrive in.
    """
    if rows.size == 0:
        return
    order = np.lexsort((partners, -vals, rows))
    rows, vals, partners = rows[order], vals[order], partners[order]
    first = np.ones(rows.size, dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    rows, vals, partners = rows[first], vals[first], partners[first]
    cur, cur_p = row_max[rows], best[rows]
    better = (vals > cur) | ((vals == cur) & (partners < cur_p))
    row_max[rows[better]] = vals[better]
    best[rows[better]] = partners[better]


def _scan_blocks(
    x: np.ndarray,
    home: Sequence[np.ndarray],
    visitors: Sequence[np.ndarray],
    threshold: float,
    codes: np.ndarray | None,
    labels: np.ndarray,
    visits: np.ndarray,
    device: str | _GpuSims = "cpu",
    max_elements: int = 1 << 27,
    chunk: int = _SCAN_CHUNK,
) -> _Scan:
    """The pairs :func:`_verify_blocks` finds, reduced on the fly to what grouping needs.

    Same blocks and the same test (similarity >= ``threshold``, not the row
    itself, same type unless ``codes`` is None), but no pair is stored: each block
    is processed in chunks of at most ``chunk`` similarities, which update a
    union-find, the per-row min/max similarity and best partner, and the count of
    distinct pairs. Memory is linear in the rows, so a pile of near-identical
    rows costs time for its comparisons but no quadratic list of pairs.

    ``visits`` holds each row's home cluster and probed clusters. A pair met in
    cluster ``labels[h]`` with ``v`` visiting is met a second time, with the roles
    swapped, exactly when ``labels[v]`` is among ``h``'s visits; it is counted
    once, in the orientation with the lower visitor index when both exist.
    """
    n = x.shape[0]
    comparisons, groups = _padded_groups(home, visitors, x.shape[1], max_elements)
    forest = _Forest(n)
    row_min = np.full(n, np.inf, dtype=np.float32)
    row_max = np.full(n, -np.inf, dtype=np.float32)
    best = np.full(n, -1, dtype=np.int64)
    n_pairs = 0

    gs = _sims_engine(x, threshold, device)
    torch = gs.torch if gs is not None else None

    for vi_all, hi in groups:
        n_b, n_h = hi.shape
        h_ok = hi >= 0
        hc = np.maximum(hi, 0)
        lab_h = labels[hc]
        # Home-side reductions accumulate over the visitor chunks of this group.
        h_max = np.full(hi.shape, -np.inf, dtype=np.float32)
        h_arg = np.full(hi.shape, -1, dtype=np.int64)
        h_min = np.full(hi.shape, np.inf, dtype=np.float32)
        step = max(1, chunk // max(1, n_b * n_h))
        for v0 in range(0, vi_all.shape[1], step):
            vi = vi_all[:, v0 : v0 + step]
            vc = np.maximum(vi, 0)
            ok = (vi >= 0)[:, :, None] & h_ok[:, None, :] & (vi[:, :, None] != hi[:, None, :])
            if codes is not None:
                ok &= codes[vc][:, :, None] == codes[hc][:, None, :]
            lower = vi[:, :, None] < hi[:, None, :]
            foreign = labels[vc][:, :, None] != lab_h[:, None, :]
            if gs is not None:
                dev = gs.device
                sims = gs.sims(vi, hi)
                hit = (sims >= threshold) & torch.from_numpy(ok).to(dev)
                lo = torch.where(hit, sims, torch.full_like(sims, np.inf))
                hi_s = torch.where(hit, sims, torch.full_like(sims, -np.inf))
                v_max, v_arg = (t.cpu().numpy() for t in hi_s.max(dim=2))
                c_max, c_arg = (t.cpu().numpy() for t in hi_s.max(dim=1))
                v_min = lo.min(dim=2).values.cpu().numpy()
                c_min = lo.min(dim=1).values.cpu().numpy()
                lower_t = torch.from_numpy(lower).to(dev)
                n_pairs += int((hit & lower_t).sum())
                check = hit & ~lower_t & torch.from_numpy(foreign).to(dev)
                cb, cr, cc = (t.cpu().numpy() for t in torch.nonzero(check, as_tuple=True))
            else:
                sims = np.matmul(x[vc], x[hc].transpose(0, 2, 1))
                hit = (sims >= threshold) & ok
                hi_s = np.where(hit, sims, np.float32(-np.inf))
                lo = np.where(hit, sims, np.float32(np.inf))
                v_arg, c_arg = hi_s.argmax(axis=2), hi_s.argmax(axis=1)
                v_max, c_max = hi_s.max(axis=2), hi_s.max(axis=1)
                v_min, c_min = lo.min(axis=2), lo.min(axis=1)
                n_pairs += int(np.count_nonzero(hit & lower))
                cb, cr, cc = np.nonzero(hit & ~lower & foreign)
            # Higher visitor index, different home clusters: counted unless met the other way round.
            if cb.size:
                vv, hh = vi[cb, cr], hi[cb, cc]
                n_pairs += int(np.count_nonzero(~(visits[hh] == labels[vv][:, None]).any(axis=1)))
            # Visitor side: per-row bounds and best partner.
            got = v_max > -np.inf
            _keep_best(
                row_max, best, vi[got], v_max[got].astype(np.float32), np.take_along_axis(hi, v_arg, axis=1)[got]
            )
            np.minimum.at(row_min, vi[got], v_min[got].astype(np.float32))
            # Home side: accumulate, applied after the last chunk.
            better = c_max > h_max
            h_max = np.where(better, c_max, h_max).astype(np.float32)
            h_arg = np.where(better, np.take_along_axis(vi, c_arg, axis=1), h_arg)
            h_min = np.minimum(h_min, c_min).astype(np.float32)
            # Union the pairs that join two components; roots are refreshed for every chunk.
            if got.any():
                rv = np.where(vi >= 0, forest.find(vc), -1)
                rh = np.where(h_ok, forest.find(hc), -2)
                join = rv[:, :, None] != rh[:, None, :]
                if torch is not None:
                    eb, er, ec = (
                        t.cpu().numpy() for t in torch.nonzero(hit & torch.from_numpy(join).to(dev), as_tuple=True)
                    )
                else:
                    eb, er, ec = np.nonzero(hit & join)
                forest.union(vi[eb, er], hi[eb, ec])
        got = h_max > -np.inf
        _keep_best(row_max, best, hi[got], h_max[got], h_arg[got])
        np.minimum.at(row_min, hi[got], h_min[got])

    roots = forest.find(np.arange(n, dtype=np.int64))
    return _Scan(roots, row_min, row_max, best, n_pairs, comparisons)


def _listed_pairs(
    x: np.ndarray,
    scan: _Scan,
    threshold: float,
    codes: np.ndarray | None,
    labels: np.ndarray,
    visits: np.ndarray,
    max_group_size: int,
) -> list[tuple[int, int, float]]:
    """Pairs to list: all pairs of components up to ``max_group_size`` members,
    each member's most similar pair for larger ones.

    For a small component its pairs are recomputed exactly among its members,
    restricted to the pairs blocking compares (one row visits the other's home
    cluster) and to the same type unless ``codes`` is None: the pairs
    :func:`_verify_blocks` returns for those rows.
    """
    paired = np.flatnonzero(scan.row_max > -np.inf)
    if paired.size == 0:
        return []
    order = paired[np.argsort(scan.roots[paired], kind="stable")]
    cuts = np.flatnonzero(np.diff(scan.roots[order])) + 1
    found: dict[tuple[int, int], float] = {}
    for members in np.split(order, cuts):
        if members.size <= max_group_size:
            sims = x[members] @ x[members].T
            seen = (visits[members][:, :, None] == labels[members][None, None, :]).any(axis=1)
            keep = (seen | seen.T) & (sims >= threshold)
            if codes is not None:
                keep &= codes[members][:, None] == codes[members][None, :]
            a, b = np.nonzero(np.triu(keep, 1))
            for i, j, s in zip(members[a].tolist(), members[b].tolist(), sims[a, b].tolist(), strict=True):
                found[(min(i, j), max(i, j))] = float(s)
        else:
            for i, j, s in zip(
                members.tolist(), scan.best[members].tolist(), scan.row_max[members].tolist(), strict=True
            ):
                found.setdefault((min(i, j), max(i, j)), float(s))
    return [(i, j, s) for (i, j), s in sorted(found.items())]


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
    search: PairSearch | None = None,
) -> list[MergeGroup]:
    """Merge groups from ``pairs`` (union-find), or from ``search`` when it was run
    without ``all_pairs``: then groups come from its components, ``pairs`` lists
    every pair of the groups up to ``max_group_size`` members, and larger groups
    take their min/max similarity from the per-row bounds."""
    if search is not None and search.components is not None:
        return _groups_from_components(records, search, max_group_size)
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


def _groups_from_components(
    records: Sequence[EntityRecord], search: PairSearch, max_group_size: int
) -> list[MergeGroup]:
    assert search.components is not None and search.row_min is not None and search.row_max is not None
    roots = search.components
    paired = np.flatnonzero(search.row_max > -np.inf)
    order = paired[np.argsort(roots[paired], kind="stable")]
    cuts = np.flatnonzero(np.diff(roots[order])) + 1
    pairs_by_root: dict[int, list[tuple[int, int, float]]] = {}
    for p in search.pairs:
        pairs_by_root.setdefault(int(roots[p[0]]), []).append(p)

    groups: list[MergeGroup] = []
    for idxs in np.split(order, cuts) if order.size else []:
        members = [records[i] for i in idxs.tolist()]
        target = choose_target(members)
        sources = sorted(r.name for r in members if r.name != target.name)
        gpairs = pairs_by_root.get(int(roots[idxs[0]]), [])
        complete = len(members) <= max_group_size
        if complete and gpairs:
            sims = [s for _, _, s in gpairs]
            lo, hi = min(sims), max(sims)
        else:
            lo, hi = float(search.row_min[idxs].min()), float(search.row_max[idxs].max())
        types = sorted({r.entity_type for r in members})
        groups.append(
            MergeGroup(
                group_id=group_id_for(target.name, sources),
                target=target.name,
                sources=sources,
                entity_type=types[0] if len(types) == 1 else "|".join(types),
                size=len(members),
                min_similarity=round(lo, 6),
                max_similarity=round(hi, 6),
                needs_review=len(members) > max_group_size,
                pairs=[(records[i].name, records[j].name, round(s, 6)) for i, j, s in gpairs],
                pairs_complete=complete,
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
    search = blocked_pairs(vectors, [r.entity_type for r in records], config, all_pairs=False)
    t1 = time.perf_counter()
    groups = build_groups(records, search.pairs, config.max_group_size, search=search)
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
        n_pairs=search.n_pairs,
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
