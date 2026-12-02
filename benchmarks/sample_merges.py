"""Draw a labelling sample from a dedup plan: one row per proposed merge (source -> target).

The sample is stratified by similarity (equal share per similarity band), so the
precision near the threshold is measured, not only the easy near-1.0 pairs.
Descriptions come from the graph so the merge can be judged without opening it.

    python benchmarks/sample_merges.py --working-dir benchmarks/data/rag_mix \
        --plan benchmarks/out/plan_mix.json --n 100 --out benchmarks/results/merge_sample.csv

Fill the ``label`` column with ``1`` (same real-world thing: merge is correct),
``0`` (different things) or ``?`` (cannot tell). ``precision.py`` reads it back.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import random
from pathlib import Path

from lightrag import LightRAG
from local_llm import llm_model_func, make_embedding_func

from emeans_lightrag import DedupPlan


def merges(plan: DedupPlan) -> list[dict]:
    rows = []
    for g in plan.groups:
        if g.needs_review:
            continue
        best: dict[str, float] = {}
        for a, b, s in g.pairs:
            for name in (a, b):
                best[name] = max(best.get(name, -1.0), s)
        for src in g.sources:
            rows.append(
                {
                    "group_id": g.group_id,
                    "target": g.target,
                    "source": src,
                    "entity_type": g.entity_type,
                    "similarity": round(best.get(src, 0.0), 4),
                    "group_size": g.size,
                }
            )
    return rows


def stratified(rows: list[dict], n: int, bands: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if len(rows) <= n:
        return rows
    lo, hi = min(r["similarity"] for r in rows), max(r["similarity"] for r in rows)
    width = (hi - lo) / bands or 1.0
    buckets: list[list[dict]] = [[] for _ in range(bands)]
    for r in rows:
        buckets[min(bands - 1, int((r["similarity"] - lo) / width))].append(r)
    out: list[dict] = []
    per = n // bands
    for b in buckets:
        out.extend(rng.sample(b, min(per, len(b))))
    rest = [r for r in rows if r not in out]
    out.extend(rng.sample(rest, n - len(out)))
    return sorted(out, key=lambda r: r["similarity"])


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--bands", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plan = DedupPlan.read_json(args.plan)
    sample = stratified(merges(plan), args.n, args.bands, args.seed)
    rag = LightRAG(working_dir=args.working_dir, llm_model_func=llm_model_func, embedding_func=make_embedding_func())
    await rag.initialize_storages()
    try:
        names = sorted({r["source"] for r in sample} | {r["target"] for r in sample})
        nodes = await rag.chunk_entity_relation_graph.get_nodes_batch(names)
    finally:
        await rag.finalize_storages()

    def desc(name: str) -> str:
        return " ".join(str((nodes.get(name) or {}).get("description", "")).split())[:400]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "label",
                "similarity",
                "entity_type",
                "source",
                "target",
                "source_description",
                "target_description",
                "group_id",
                "group_size",
                "note",
            ],
        )
        w.writeheader()
        for r in sample:
            w.writerow(
                {
                    "label": "",
                    **r,
                    "source_description": desc(r["source"]),
                    "target_description": desc(r["target"]),
                    "note": "",
                }
            )
    print(f"{len(sample)} of {len(merges(plan))} merges written to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
