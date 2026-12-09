> Copy of `lightrag/tools/README_ENTITY_DEDUP.md` as prepared for upstream
> contribution. This package differs from it:
>
> - Commands: `emeans-lightrag dedup` (plan), `emeans-lightrag dedup --apply
>   --from-report plan.json --log dedup_log.jsonl` (apply) and
>   `emeans-lightrag recall`, instead of `python -m lightrag.tools.entity_dedup`.
> - Backends: e-means through `emeans-core`, on the GPU when available, else on
>   the CPU (`emeans-core` installs faiss); there is no automatic
>   fallback to all pairs (`--k 1` forces all pairs).
> - The embedding function can also be given as `--embedding-func
>   package.module:factory` (and `--name-embedding-func` for names only), so
>   the `api` extra is not required.
> - Groups: the default (streamed) search takes them from
>   `emeans_core.connected_pairs` (emeans-core 0.2.5 and later) instead of a
>   union-find of its own; the groups are the same.
> - Import from `emeans_lightrag` instead of `lightrag.tools.entity_dedup`.

# Entity Deduplication (embedding similarity)

Offline companion to the manual merge API (`LightRAG.amerge_entities`).

LightRAG merges extracted entities only when their normalized names are equal,
so spelling variants of one thing ("OpenAI", "Open AI", "OpenAI Inc") stay
separate nodes, each holding a part of the facts. This tool proposes merge
groups from embedding similarity, lets an operator review them, and applies
the reviewed groups through `amerge_entities`.

- `plan` is read-only. It never calls the LLM; it embeds each entity name once
  (or, with `--vectors stored`, embeds nothing).
- Pairs above a strict cosine threshold (default `0.95`) are proposed.
  Entities of different `entity_type` are never grouped unless `--cross-type`.
- Groups are the connected sets of the accepted pairs. The kept name (the
  merge target) is the member with the most chunk references, then the
  shortest name. Groups larger than `--max-group-size` (default 10) are
  flagged `needs_review` and are not applied unless asked for. Their plan entry
  lists each member's most similar pair (`pairs_complete: false`) rather than
  every pair, so a pile of near-identical names stays small in memory and in
  the plan file.
- `apply` calls `amerge_entities(sources, target)` once per group, with the
  stored source names, exactly as a manual merge from the WebUI or REST API
  would.

## Usage

The tool reads `WORKING_DIR`, `WORKSPACE`, the `LIGHTRAG_*_STORAGE` variables
and the `EMBEDDING_*` settings from `.env`, like the server. Embedding names
and applying need the `api` extra (`pip install "lightrag-hku[api]"`), which
builds the configured embedding function.

```bash
# 1. Plan (nothing is modified): a JSON plan, and a CSV with one row per merge
python -m lightrag.tools.entity_dedup plan --out plan.json --csv plan.csv

# 2. Review the CSV, then apply exactly the reviewed plan (resumable)
python -m lightrag.tools.entity_dedup apply --plan plan.json --log dedup_log.jsonl

# Optional: blocking recall against comparing all pairs
python -m lightrag.tools.entity_dedup recall --cluster-sizes 10,25,50 --neighbor-clusters 0,1,2
```

`plan --vectors stored` reuses the entity vectors already in the vector
storage and needs no embedding model, only `EMBEDDING_DIM`. Those vectors
embed the name and the description, and the two ends of an extracted relation
often share a description, so this mode proposes many wrong pairs; use it for
a quick look, not for applying.

From Python, with your own `LightRAG` (any storage combination):

```python
from lightrag.tools.entity_dedup import DedupConfig, apply_plan, plan_dedup

plan = await plan_dedup(rag, DedupConfig(threshold=0.95))
plan.write_csv("plan.csv")
counts = await apply_plan(rag, plan, "dedup_log.jsonl")
```

## Choosing the threshold

The threshold belongs to the embedding model. On one measured graph (20
UltraDomain documents extracted by Qwen3.5-9B Q8_0; setup in the emeans-lightrag
README, "Model-dependent results"), 0.95 on bge-m3 entity names gave 91 %
(31/34) correct merges in a labelled sample (from the 5-epoch plans of 2026-12-02), while another model
(embeddinggemma-2) needed 0.98 for about the same precision (90 %, 52/58),
because it scores any two names higher. Before applying with a new model, label a sample of the
CSV around the threshold. `min_similarity` per group shows its weakest link.

Names alone cannot tell numbered or ordinal siblings apart ("Table 10" /
"Table 11", "Henry V" / "Henry VI"): they score as high as true variants.
Review those groups by hand.

## Speed and blocking

Comparing every entity with every other is quadratic. When
`faiss.contrib.e_means` is importable (faiss-cpu >= 1.16, in the
`offline-storage` extra), the tool clusters the name vectors with e-means into
`n / 10` clusters (`--cluster-size`) and compares each entity only with its own
cluster and its 2 nearest other clusters (`--neighbor-clusters`). Every
candidate pair is then checked with the exact cosine, so blocking can miss a
pair but never invents one. `recall` measures what it misses. Without faiss
>= 1.16 the tool compares all pairs: a whole plan took 0.4 s at 10 000
entities, 14 s at 50 000 on one desktop CPU (768-d vectors), then quadratic.
Measurements and the choice of defaults:
`docs/design/EntityDedupBlocking.md` in the upstream version.

## Safety

- `plan` reads the graph labels, nodes, chunk tracking rows and (with
  `--vectors stored`) the entity vectors. Nothing is written.
- `apply` writes only through `amerge_entities`, inside LightRAG's admin write
  gate: each merge takes the workspace admin lock, so it never interleaves
  with another admin edit. Only with `NetworkXStorage` (or OpenSearch chunk
  tracking) does the gate also reserve the pipeline; on other backends a
  merge is not ordered against ingestion, so run `apply` while no ingestion
  is in progress.
- Each group is logged as one JSON line (`done`, `skipped`, `failed`). A rerun
  with the same log skips the groups already `done` or `skipped`. Before each merge the
  sources are re-read from the graph: a source that no longer exists is left
  out, and a group with none left is logged `skipped`.
- A merge cannot be undone by this tool. Keep the plan and the log.

## Limitations

- No LLM confirmation step. Automatic merging at indexing time, with LLM
  confirmation and conflict detection, is a different feature; this tool is
  the offline, reviewable counterpart and can produce its candidates.
- Entities without a stored vector are listed in the plan (`without_vector`)
  only in `--vectors stored` mode; in the default mode every entity is
  embedded.
