"""Ingest UltraDomain documents into a LightRAG working dir with the local LLM.

    python benchmarks/ingest_ultradomain.py --jsonl benchmarks/data/ultradomain/mix.jsonl \
        --working-dir benchmarks/data/rag_mix --docs 20

Documents are taken in file order of their first appearance (deterministic) and inserted with stable ids,
so a rerun with a larger --docs only adds the new ones (LightRAG skips known ids).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from lightrag import LightRAG
from local_llm import llm_model_func, make_embedding_func


def unique_docs(jsonl: Path) -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ctx = row["context"]
        if ctx not in seen:
            seen[ctx] = f"ud-{jsonl.stem}-{len(seen):03d}"
    return [(doc_id, ctx) for ctx, doc_id in seen.items()]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--docs", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=4, help="LLM calls in flight (match llama-server -np)")
    args = ap.parse_args()

    docs = unique_docs(args.jsonl)[: args.docs]
    rag = LightRAG(
        working_dir=args.working_dir,
        llm_model_func=llm_model_func,
        llm_model_name="local",
        llm_model_max_async=args.parallel,
        embedding_func=make_embedding_func(),
        max_parallel_insert=2,
    )
    await rag.initialize_storages()
    # LightRAG never retries FAILED documents on its own: drop them so they are inserted again.
    # Chunks extracted before the failure come back from the LLM response cache.
    for doc_id, _ in docs:
        status = await rag.doc_status.get_by_id(doc_id)
        if status and str(status.get("status", "")).lower().endswith("failed"):
            print(f"re-inserting failed document {doc_id}", flush=True)
            await rag.adelete_by_doc_id(doc_id)
    # Only insert documents LightRAG does not know yet: re-inserting a known one makes
    # LightRAG record a "dup-..." FAILED entry for it (harmless, but noise in doc_status).
    known = {i for i, _ in docs if await rag.doc_status.get_by_id(i)}
    todo = [(i, c) for i, c in docs if i not in known]
    t0 = time.perf_counter()
    try:
        if todo:
            await rag.ainsert([c for _, c in todo], ids=[i for i, _ in todo], file_paths=[f"{i}.txt" for i, _ in todo])
        # Documents reset to PENDING after an interruption are picked up here.
        await rag.apipeline_process_enqueue_documents()
        labels = await rag.chunk_entity_relation_graph.get_all_labels()
    finally:
        await rag.finalize_storages()
    print(json.dumps({"docs": len(docs), "entities": len(labels), "seconds": round(time.perf_counter() - t0, 1)}))


if __name__ == "__main__":
    asyncio.run(main())
