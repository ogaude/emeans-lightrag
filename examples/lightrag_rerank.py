"""Use EmeansDiversityReranker as LightRAG's rerank_model_func.

The reranker re-embeds the retrieved chunks with the embedding function you
give it (cached), clusters them with e-means and keeps the most relevant chunk
of each cluster, so repeated passages do not fill the context.
"""

import asyncio

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed

from emeans_lightrag import EmeansDiversityReranker


async def main() -> None:
    reranker = EmeansDiversityReranker(openai_embed)  # optionally: base_rerank_func=<a cross-encoder rerank func>
    rag = LightRAG(
        working_dir="./rag_storage",
        llm_model_func=gpt_4o_mini_complete,
        embedding_func=openai_embed,
        rerank_model_func=reranker,
    )
    await rag.initialize_storages()
    try:
        answer = await rag.aquery(
            "What are the main themes?",
            param=QueryParam(mode="mix", enable_rerank=True, chunk_top_k=10),
        )
        print(answer)
        print(reranker.stats)
    finally:
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
