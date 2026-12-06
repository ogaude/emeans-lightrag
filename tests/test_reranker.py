from __future__ import annotations

import numpy as np
from _fixture import embed_texts

from emeans_lightrag import EmeansDiversityReranker

DOCS = [
    "The Eiffel Tower is in Paris.",
    "The Eiffel Tower is in Paris!",
    "the eiffel tower is in paris.",
    "Berlin has a television tower.",
    "Tokyo Skytree is the tallest tower in Japan.",
    "Tokyo Skytree is the tallest tower in Japan!",
]


class CountingEmbed:
    def __init__(self):
        self.calls: list[tuple[int, str | None]] = []

    async def __call__(self, texts, context=None):
        self.calls.append((len(texts), context))
        # Embed the whole text (not just the first line) for the reranker tests.
        return embed_texts([t.replace("\n", " ") for t in texts])


async def test_near_duplicates_collapse_to_one_each():
    rr = EmeansDiversityReranker(CountingEmbed(), n_clusters=3, backend="cpu")
    out = await rr(query="Which towers are in Paris?", documents=DOCS)
    kept = {DOCS[r["index"]].lower().rstrip(".!") for r in out}
    assert len(out) == 3 and len(kept) == 3
    assert all(set(r) == {"index", "relevance_score"} for r in out)
    scores = [r["relevance_score"] for r in out]
    assert scores == sorted(scores, reverse=True) and all(0.0 <= s <= 1.0 for s in scores)


async def test_top_n_bounds_result_and_sets_cluster_count():
    rr = EmeansDiversityReranker(CountingEmbed(), backend="cpu")
    assert len(await rr(query="tower", documents=DOCS, top_n=2)) == 2


async def test_embeddings_are_cached_and_context_is_passed():
    embed = CountingEmbed()
    rr = EmeansDiversityReranker(embed, n_clusters=3, backend="cpu")
    await rr(query="q1", documents=DOCS)
    await rr(query="q2", documents=DOCS)
    doc_calls = [n for n, ctx in embed.calls if ctx == "document"]
    assert doc_calls == [len(DOCS)]  # second call is all cache hits
    assert "query" in {ctx for _, ctx in embed.calls}
    assert rr.stats["cache_hits"] == len(DOCS)


async def test_plain_embedding_function_without_context_kwarg():
    async def plain(texts):
        return embed_texts(texts)

    out = await EmeansDiversityReranker(plain, backend="cpu")(query="q", documents=DOCS[:2])
    assert len(out) == 2  # below min_documents: scored, not clustered


async def test_base_reranker_supplies_relevance():
    async def base(query, documents, top_n=None):
        return [{"index": i, "relevance_score": 1.0 - i / 10} for i in range(len(documents))]

    rr = EmeansDiversityReranker(CountingEmbed(), base_rerank_func=base, n_clusters=3, backend="cpu")
    out = await rr(query="q", documents=DOCS)
    assert out[0] == {"index": 0, "relevance_score": 1.0}
    assert 3 in {r["index"] for r in out}  # Berlin is its own cluster


def test_survives_lightrag_deepcopy_of_global_config():
    import copy

    rr = EmeansDiversityReranker(CountingEmbed())
    assert copy.deepcopy({"rerank_model_func": rr})["rerank_model_func"] is rr


def test_select_keeps_per_cluster():
    rr = EmeansDiversityReranker(CountingEmbed(), n_clusters=2, per_cluster=2, backend="cpu")
    vecs = np.array([[1, 0], [0.99, 0.1], [0.98, 0.2], [0, 1], [0.1, 0.99]], dtype=np.float32)
    keep = rr.select(vecs, np.array([0.9, 0.8, 0.7, 0.6, 0.5]))
    assert keep == [0, 1, 3, 4]


async def test_works_as_lightrag_rerank_model_func(tmp_path):
    """LightRAG's own naive retrieval calls the reranker and uses its order (no LLM needed)."""
    from _fixture import _no_llm, make_embedding_func
    from lightrag import LightRAG, QueryParam

    embed = make_embedding_func()
    # Berlin falls below LightRAG's cosine cutoff: the retrieved chunks cover two topics.
    rr = EmeansDiversityReranker(embed, n_clusters=2, backend="cpu")
    rag = LightRAG(working_dir=str(tmp_path / "rr"), llm_model_func=_no_llm, embedding_func=embed, rerank_model_func=rr)
    await rag.initialize_storages()
    try:
        await rag.ainsert_custom_kg(
            {
                "chunks": [{"content": d, "source_id": f"c{i}", "file_path": "t.txt"} for i, d in enumerate(DOCS)],
                "entities": [],
                "relationships": [],
            }
        )
        ctx = await rag.aquery(
            "Eiffel Tower Paris",
            param=QueryParam(mode="naive", only_need_context=True, enable_rerank=True, chunk_top_k=6, top_k=6),
        )
    finally:
        await rag.finalize_storages()
    assert rr.stats["calls"] >= 1
    text = ctx if isinstance(ctx, str) else str(ctx)
    assert text.lower().count("eiffel tower is in paris") == 1
