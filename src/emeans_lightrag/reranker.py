"""A diversity reranker for LightRAG's ``rerank_model_func`` hook.

LightRAG retrieves the chunks most similar to the query, and in a corpus with
repeated passages (boilerplate, the same fact in several documents, one table
OCR'd several times) many of those chunks say the same thing. This reranker
clusters the retrieved chunks with e-means and keeps the most relevant chunk
of each cluster, so the context window holds distinct passages.

Contract (``lightrag.utils._rerank_documents``): LightRAG calls
``await rerank(query=..., documents=[str, ...], top_n=int | None)`` and expects
``[{"index": i, "relevance_score": float}, ...]``. It then **re-sorts by
``relevance_score``** and drops results below ``min_rerank_score``, so the
reranker must return a meaningful relevance, not just an order. The hook only
receives texts, so the chunks are re-embedded with the embedding function the
caller passes (normally the one LightRAG itself uses); embeddings are cached by
text hash.

Relevance comes from ``base_rerank_func`` when one is given (any LightRAG
rerank function, e.g. a cross-encoder API), else from the cosine similarity
between the query and chunk embeddings, clipped to ``[0, 1]``.

At query time the candidate set is small (tens of chunks), so clustering runs
on the CPU by default; a GPU brings nothing at this size.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import numpy as np

from ._backend import BackendUnavailable, _normalize, cluster

RerankFunc = Callable[..., Awaitable[list[dict[str, Any]]]]


class EmeansDiversityReranker:
    """Keep the best chunk per e-means cluster of the retrieved chunks.

    :param embedding_func: async ``f(texts) -> np.ndarray`` (a LightRAG
        ``EmbeddingFunc`` works; ``context="query"/"document"`` is passed when
        the function accepts it).
    :param base_rerank_func: optional LightRAG rerank function giving the
        relevance scores. Without it, query/chunk cosine similarity is used.
    :param n_clusters: clusters per call. Default: ``top_n`` when LightRAG
        passes one, else ``ceil(n / cluster_size)``.
    :param cluster_size: average chunks per cluster when ``n_clusters`` and
        ``top_n`` are both absent.
    :param per_cluster: chunks kept per cluster (default 1).
    :param min_documents: below this many documents, no clustering is done and
        the documents are only scored (diversity has nothing to work with).
    :param backend: clustering backend, ``"cpu"`` by default; falls back to
        ``"numpy"`` when e-means is not installed.
    :param cache_size: embeddings kept in the in-memory LRU cache.
    """

    def __init__(
        self,
        embedding_func: Callable[..., Awaitable[np.ndarray]],
        *,
        base_rerank_func: RerankFunc | None = None,
        n_clusters: int | None = None,
        cluster_size: int = 3,
        per_cluster: int = 1,
        min_documents: int = 4,
        backend: str = "cpu",
        seed: int = 1234,
        cache_size: int = 20_000,
    ) -> None:
        if per_cluster < 1:
            raise ValueError("per_cluster must be >= 1")
        self.embedding_func = embedding_func
        self.base_rerank_func = base_rerank_func
        self.n_clusters = n_clusters
        self.cluster_size = max(1, cluster_size)
        self.per_cluster = per_cluster
        self.min_documents = min_documents
        self.backend = backend
        self.seed = seed
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.stats = {"calls": 0, "documents": 0, "kept": 0, "embedded": 0, "cache_hits": 0}

    # LightRAG builds its global_config with dataclasses.asdict(self), which
    # deep-copies every field on each query; functions survive that by reference,
    # instances do not. Behave like a function so the embedding cache and stats
    # are shared across queries (lightrag-hku 1.4.x passes the hook unwrapped).
    def __copy__(self) -> EmeansDiversityReranker:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> EmeansDiversityReranker:
        return self

    # -- embeddings ------------------------------------------------------- #

    async def _embed(self, texts: list[str], context: str) -> np.ndarray:
        try:
            out = await self.embedding_func(texts, context=context)
        except TypeError:  # a plain function without the context keyword
            out = await self.embedding_func(texts)
        return np.asarray(out, dtype=np.float32).reshape(len(texts), -1)

    async def _embed_documents(self, documents: Sequence[str]) -> np.ndarray:
        keys = [hashlib.sha1(d.encode("utf-8")).hexdigest() for d in documents]
        todo = sorted({k: d for k, d in zip(keys, documents, strict=True) if k not in self._cache}.items())
        self.stats["cache_hits"] += sum(1 for k in keys if k in self._cache)
        if todo:
            vecs = await self._embed([d for _, d in todo], "document")
            self.stats["embedded"] += len(todo)
            for (k, _), v in zip(todo, vecs, strict=True):
                self._cache[k] = v
        out = np.vstack([self._cache[k] for k in keys])
        for k in keys:
            self._cache.move_to_end(k)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return out

    # -- relevance -------------------------------------------------------- #

    async def _relevance(self, query: str, documents: Sequence[str], doc_vecs: np.ndarray) -> np.ndarray:
        if self.base_rerank_func is not None:
            results = await self.base_rerank_func(query=query, documents=list(documents), top_n=None)
            scores = np.zeros(len(documents), dtype=np.float64)
            for r in results or []:
                i = r.get("index")
                if isinstance(i, int) and 0 <= i < len(documents):
                    scores[i] = max(scores[i], float(r.get("relevance_score", 0.0)))
            return scores
        q = _normalize(await self._embed([query], "query"))[0]
        return np.clip(_normalize(doc_vecs) @ q, 0.0, 1.0).astype(np.float64)

    # -- hook ------------------------------------------------------------- #

    async def __call__(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        **_kwargs: Any,
    ) -> list[dict[str, Any]]:
        n = len(documents)
        self.stats["calls"] += 1
        self.stats["documents"] += n
        if n == 0:
            return []
        doc_vecs = await self._embed_documents(documents)
        scores = await self._relevance(query, documents, doc_vecs)
        keep = self.select(doc_vecs, scores, top_n)
        self.stats["kept"] += len(keep)
        return [{"index": int(i), "relevance_score": float(scores[i])} for i in keep]

    def select(self, doc_vecs: np.ndarray, scores: np.ndarray, top_n: int | None = None) -> list[int]:
        """Indices kept, best first: the top ``per_cluster`` of each cluster."""
        n = doc_vecs.shape[0]
        order = list(np.argsort(-scores, kind="stable"))
        if n < self.min_documents:
            return order[: top_n or n]
        k = self.n_clusters or (top_n if top_n else math.ceil(n / self.cluster_size))
        k = max(1, min(k, n))
        try:
            labels = cluster(doc_vecs, k, backend=self.backend, seed=self.seed).labels
        except BackendUnavailable:
            labels = cluster(doc_vecs, k, backend="numpy", seed=self.seed).labels
        taken: dict[int, int] = {}
        keep: list[int] = []
        for i in order:
            c = int(labels[i])
            if taken.get(c, 0) < self.per_cluster:
                taken[c] = taken.get(c, 0) + 1
                keep.append(int(i))
        return keep[:top_n] if top_n else keep
