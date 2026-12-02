# Entity Deduplication (embedding similarity)

> Draft of `lightrag/tools/README_ENTITY_DEDUP.md` for a possible upstream
> contribution. In this repository the command is `emeans-lightrag dedup`; the
> upstream form would be `python -m lightrag.tools.entity_dedup`. Nothing has
> been proposed upstream yet (see [UPSTREAM.md](../UPSTREAM.md)).

Offline companion to the manual merge API (`LightRAG.amerge_entities`).

LightRAG merges extracted entities only when their normalized names are equal,
so spelling variants of one thing ("OpenAI", "Open AI", "OpenAI Inc") stay
separate nodes, each holding a part of the facts. This tool proposes merge groups
from the entity embeddings the entity vector storage **already holds**, lets an
operator review them, and applies the reviewed groups through
`amerge_entities`.

- The plan is read-only: no LLM call, no embedding call, no write.
- Pairs are proposed by cosine similarity of the stored entity vectors, above a
  strict threshold (default `0.95`). Entities of different `entity_type` are
  never grouped unless `--cross-type` is given.
- Groups come from union-find over the accepted pairs. The kept name (the
  merge target) is the member with the most chunk references, then the shortest
  name. Groups larger than `--max-group-size` (default 10) are flagged
  `needs_review` and are not applied unless asked for, because single-linkage
  chains can join members that are not similar to each other.
- Applying calls `amerge_entities(sources, target)` once per group, with the
  STORED source names, inside the admin write gate, exactly as a manual merge
  from the WebUI or REST API would.

## How candidate pairs are found

Each entity name is embedded once with the rag's embedding function
(`--vectors names`, default). The stored entity vectors are not used by default:
they embed name + description, and the two ends of an extracted relation often
share a description, which makes unrelated entities look near-identical
(`--vectors stored` keeps them available for an embedding-free dry run).

Comparing every entity with every other is quadratic. The tool clusters the
unit-norm name vectors with e-means (mini-batch clustering; `k = n / 10` by
default) and compares each entity only with the entities of its own cluster and
of its `--neighbor-clusters` (default 2) nearest other clusters. Each candidate
pair is then checked with the exact cosine similarity, so blocking can miss a
pair but never invents one. `emeans-lightrag recall` measures how many it
misses against exhaustive search on a sample (see *Choosing k*).

Below roughly 10 000 entities an exhaustive comparison is as fast as blocking
on a CPU; `--k 1` (one cluster) makes the search exhaustive.

## Usage

CLI (honors `WORKING_DIR` / `WORKSPACE` and the `LIGHTRAG_*_STORAGE` variables
from `.env`, like the server):

```bash
# Plan (dry run: nothing is modified). Writes a JSON plan and a CSV for review.
emeans-lightrag dedup --working-dir ./rag_storage --threshold 0.95 \
    --out plan.json --csv plan.csv

# Apply exactly the reviewed plan; resumable through the JSONL log
emeans-lightrag dedup --working-dir ./rag_storage --apply \
    --from-report plan.json --log dedup_log.jsonl

# Measure blocking recall for several cluster sizes before choosing k
emeans-lightrag recall --working-dir ./rag_storage --threshold 0.95 \
    --cluster-sizes 25,50,100,200 --neighbor-clusters 0,1,2 --sample 2000
```

A dry run needs the embedding dimension only (to open the vector storage):
`--embedding-dim`, `EMBEDDING_DIM`, or read from `vdb_entities.json`.
`--apply` needs the real embedding function, because `amerge_entities`
re-embeds each merged entity: on lightrag-hku >= 1.5 it is built from the
`EMBEDDING_*` variables in `.env` (as `rebuild_vdb` does, needs the `api`
extra); otherwise pass `--embedding-func package.module:factory`.

Library (any storage combination, your own `LightRAG` construction):

```python
from emeans_lightrag import DedupConfig, apply_plan, plan_dedup

plan = await plan_dedup(rag, DedupConfig(threshold=0.95))
plan.write_json("plan.json")
counts = await apply_plan(rag, plan, "dedup_log.jsonl")
```

## Choosing the threshold and k

- **Threshold** depends on the embedding model: a model that maps every
  name of a domain close together needs a higher one. Read the CSV around the
  threshold before applying; `min_similarity` per group shows the weakest link.
- **k** only trades time for recall. Run `recall`: pick the largest cluster size
  whose recall is at your target (the CLI's default of 50 entities per cluster
  with 2 neighbor clusters). Neighbor clusters are the cheap way to raise
  recall: they catch pairs that straddle a cluster boundary.

## Safety

- The plan reads `iter_labels` (or `get_all_labels`), `get_nodes_batch`, the
  `entity_chunks` tracking rows and `get_vectors_by_ids`. Nothing is written.
- `--apply` writes only through `amerge_entities`, which takes the workspace
  admin lock (and on `NetworkXStorage` the pipeline `busy` reservation), so it
  is ordered against the document pipeline and other admin edits. Run it while
  no ingestion is in progress anyway: a long merge series holds the gate group
  by group.
- Each group is logged as one JSON line (`done`, `skipped`, `failed`). A rerun
  with the same log skips the groups already `done`. Before each merge the
  sources are re-read from the graph: a source that no longer exists (merged
  by an interrupted run, deleted since the plan) is dropped from the call; a
  group with none left is logged `skipped`.
- A merge is not reversible by this tool. Keep the plan and the log; review
  the CSV before `--apply`. `--from-report` applies exactly the reviewed plan
  instead of recomputing it.
- Entities without a stored vector (an interrupted vector upsert) are listed
  in the plan (`without_vector`) and never merged; `rebuild_vdb` repairs them.

## Limitations

- Similarity is computed on the entity vector content LightRAG stores (name and
  description), not on the name alone: two different things with near-identical
  descriptions can be proposed. Precision depends on the embedding model and the
  threshold; review the plan.
- There is no LLM confirmation step. The maintainers' design for automatic
  merging (indexing time, top-n candidates, LLM confirmation, conflict
  detection) is a different feature; this tool is the offline, reviewable
  counterpart, and could feed such a confirmation step.
