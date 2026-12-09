"""Find (and optionally merge) near-duplicate entities in an existing LightRAG working dir.

Uses your own LightRAG construction, so any storage backend works. A dry run
needs no LLM; it embeds each entity name once (``DedupConfig(vectors="stored")``
reads the stored vectors instead and makes no embedding calls). Applying
re-embeds each merged entity, so pass the same embedding function the working
dir was built with.

    OPENAI_API_KEY=... python examples/lightrag_dedup.py ./rag_storage            # dry run
    OPENAI_API_KEY=... python examples/lightrag_dedup.py ./rag_storage --apply
"""

import asyncio
import sys

from lightrag import LightRAG
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed

from emeans_lightrag import DedupConfig, apply_plan, plan_dedup


async def main(working_dir: str, apply: bool) -> None:
    rag = LightRAG(working_dir=working_dir, llm_model_func=gpt_4o_mini_complete, embedding_func=openai_embed)
    await rag.initialize_storages()
    try:
        plan = await plan_dedup(rag, DedupConfig(threshold=0.95, cluster_size=10, neighbor_clusters=2))
        print(
            f"{plan.n_entities} entities, {len(plan.groups)} groups, {plan.n_merges} merges "
            f"(clustering: {plan.cluster_backend}, k={plan.k})"
        )
        for g in plan.groups[:20]:
            print(f"  {g.target!r} <- {g.sources}  [{g.entity_type}, min sim {g.min_similarity:.3f}]")
        plan.write_json("dedup_plan.json")
        if apply:
            print(await apply_plan(rag, plan, "dedup_log.jsonl"))
    finally:
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "./rag_storage", "--apply" in sys.argv))
