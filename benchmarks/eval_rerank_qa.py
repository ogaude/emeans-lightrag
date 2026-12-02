"""Answer quality and latency with / without EmeansDiversityReranker on UltraDomain QA.

Only questions whose source document is in the working dir are asked. Each is
answered twice by the same LightRAG instance (same retrieval settings), once with
``enable_rerank=False`` and once with ``enable_rerank=True``. Scores:

- ``f1``: best token F1 between the answer and any gold answer (SQuAD-style).
  Long generated answers get low absolute F1; compare the two conditions only.
- ``judge``: the local LLM is asked whether the answer states the gold answer
  (yes/no). Same model as the answerer, so biased, but equally for both arms.

    python benchmarks/eval_rerank_qa.py --jsonl benchmarks/data/ultradomain/mix.jsonl \
        --working-dir benchmarks/data/rag_mix --out benchmarks/results/rerank_qa.json
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import re
import statistics
import string
import time
from collections import Counter
from pathlib import Path

from ingest_ultradomain import unique_docs
from lightrag import LightRAG, QueryParam
from local_llm import llm_model_func, make_embedding_func

from emeans_lightrag import EmeansDiversityReranker


def normalize(text: str) -> list[str]:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def gold_answers(raw) -> list[str]:
    if isinstance(raw, list):
        return [str(a) for a in raw]
    try:
        val = ast.literal_eval(raw)
        return [str(a) for a in val] if isinstance(val, list) else [str(val)]
    except (ValueError, SyntaxError):
        return [str(raw)]


JUDGE = (
    "Question: {q}\nReference answer: {gold}\nCandidate answer: {pred}\n\n"
    "Does the candidate answer state the same fact as the reference answer? "
    "Answer with exactly one word: yes or no."
)


async def judge(q: str, gold: list[str], pred: str) -> int:
    out = await llm_model_func(JUDGE.format(q=q, gold=" / ".join(gold), pred=pred[:3000]))
    return 1 if out.strip().lower().startswith("yes") else 0


class TimedReranker(EmeansDiversityReranker):
    seconds: float = 0.0

    async def __call__(self, query, documents, top_n=None, **kw):
        t0 = time.perf_counter()
        try:
            return await super().__call__(query, documents, top_n=top_n, **kw)
        finally:
            self.seconds += time.perf_counter() - t0


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--docs", type=int, default=1000, help="only questions on the first N documents")
    ap.add_argument("--mode", default="mix")
    ap.add_argument("--chunk-top-k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--max-total-tokens",
        type=int,
        default=16000,
        help="LightRAG query context budget; must fit the server's per-slot context minus the answer",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    docs = dict(unique_docs(args.jsonl)[: args.docs])
    ingested = set(docs.values())
    questions = []
    for line in args.jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["context"] in ingested:
                questions.append({"q": row["input"], "gold": gold_answers(row["answers"]), "id": row["_id"]})
    if args.limit:
        questions = questions[: args.limit]

    embed = make_embedding_func()
    reranker = TimedReranker(embed)
    rag = LightRAG(
        working_dir=args.working_dir,
        llm_model_func=llm_model_func,
        embedding_func=embed,
        rerank_model_func=reranker,
        enable_llm_cache=False,
    )
    await rag.initialize_storages()
    results = []
    try:
        for i, item in enumerate(questions):
            row = {"id": item["id"], "question": item["q"], "gold": item["gold"]}
            for arm, rerank in (("baseline", False), ("emeans_rerank", True)):
                before = reranker.seconds
                t0 = time.perf_counter()
                ans = await rag.aquery(
                    item["q"],
                    param=QueryParam(
                        mode=args.mode,
                        enable_rerank=rerank,
                        chunk_top_k=args.chunk_top_k,
                        max_total_tokens=args.max_total_tokens,
                    ),
                )
                row[arm] = {
                    "answer": ans,
                    "seconds": time.perf_counter() - t0,
                    "rerank_seconds": reranker.seconds - before,
                    "f1": max(f1(ans, g) for g in item["gold"]),
                    "judge": await judge(item["q"], item["gold"], ans),
                }
            results.append(row)
            print(
                f"[{i + 1}/{len(questions)}] base judge={row['baseline']['judge']} "
                f"rr judge={row['emeans_rerank']['judge']}",
                flush=True,
            )
    finally:
        await rag.finalize_storages()

    summary = {}
    for arm in ("baseline", "emeans_rerank"):
        summary[arm] = {
            "judge_accuracy": statistics.mean(r[arm]["judge"] for r in results),
            "f1_mean": statistics.mean(r[arm]["f1"] for r in results),
            "seconds_median": statistics.median(r[arm]["seconds"] for r in results),
            "rerank_seconds_median": statistics.median(r[arm]["rerank_seconds"] for r in results),
        }
    summary["n"] = len(results)
    summary["wins_losses_ties"] = [
        sum(r["emeans_rerank"]["judge"] > r["baseline"]["judge"] for r in results),
        sum(r["emeans_rerank"]["judge"] < r["baseline"]["judge"] for r in results),
        sum(r["emeans_rerank"]["judge"] == r["baseline"]["judge"] for r in results),
    ]
    summary["reranker_stats"] = reranker.stats
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {"summary": summary, "args": {k: str(v) for k, v in vars(args).items()}, "results": results},
            indent=2,
            ensure_ascii=False,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
