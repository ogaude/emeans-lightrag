# emeans-lightrag

[e-means](https://github.com/ogaude/e-means-rocm) (mini-batch clustering from faiss
`contrib/e_means`, with an AMD ROCm port) for [LightRAG](https://github.com/HKUDS/LightRAG):

- **Entity deduplication.** LightRAG merges entities only when their normalized
  names are equal, so "OpenAI", "Open AI" and "OpenAI Inc" stay three nodes. This
  tool proposes merge groups from the entity vectors LightRAG already stores,
  writes a reviewable plan, and applies it through LightRAG's own
  `amerge_entities`.
- **Diversity reranker.** `EmeansDiversityReranker` plugs into LightRAG's
  `rerank_model_func`, clusters the
  retrieved chunks and keeps the most relevant chunk per cluster, so repeated
  passages do not fill the context window.

Personal project, MIT. Not affiliated with HKUDS or Meta. The entity-dedup part is
laid out to become a `lightrag/tools/` contribution later; see [UPSTREAM.md](UPSTREAM.md).

## Install

```bash
pip install emeans-lightrag                 # numpy fallback only
pip install "emeans-lightrag[emeans]"       # + e-means on CPU (faiss-cpu >= 1.16)
```

GPU (AMD ROCm or NVIDIA): install a GPU build of PyTorch **first**, then the
`gpu` extra (`emeans-rocm`). torch is deliberately not a dependency: pip would
otherwise replace a ROCm torch with the default CUDA wheel.

```bash
# AMD RX 9000 (gfx1200), ROCm 10.1 -- see the e-means-rocm README for other GPUs
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.14.0+rocm10.1.0"
pip install "emeans-lightrag[gpu]"
```

Requires Python >= 3.11 and `lightrag-hku >= 1.4.9` (tested with 1.4.16 and 1.5.8).

| Backend | When `auto` picks it | Library |
|---|---|---|
| `gpu` | torch sees a GPU and e-means is installed | `emeans_rocm.Emeans` or `faiss.contrib.e_means.Emeans` |
| `cpu` | e-means installed, no GPU | `NumpyEmeans` (exact Faiss assignment) |
| `numpy` | no e-means | spherical Lloyd iterations in numpy |
| `sklearn` | never (benchmark baseline) | `MiniBatchKMeans` |

## Entity deduplication

```bash
# 1. Plan (dry run, read-only): JSON plan + CSV for review
emeans-lightrag dedup --working-dir ./rag_storage --threshold 0.92 --out plan.json --csv plan.csv

# 2. Apply exactly what you reviewed; resumable through the log
emeans-lightrag dedup --working-dir ./rag_storage --apply --from-report plan.json --log dedup_log.jsonl

# 3. Optional: justify the cluster count with measured blocking recall
emeans-lightrag recall --working-dir ./rag_storage --cluster-sizes 25,50,100,200 --neighbor-clusters 0,1,2
```

How it works:

1. Read every entity name (`iter_labels`, or `get_all_labels` on older
   backends), its type and chunk references, and its stored vector
   (`get_vectors_by_ids`). Works with any LightRAG storage backend.
2. **Blocking:** cluster the vectors with e-means into `k = n / 50` clusters
   (`--cluster-size`, `--k`); compare each entity only with its own cluster and
   its 2 nearest other clusters (`--neighbor-clusters`), which catches pairs on
   a cluster boundary.
3. Keep pairs whose exact cosine is `>= --threshold`, never across
   `entity_type` (unless `--cross-type`).
4. Union-find into groups. The name kept is the one with the most chunk
   references, then the shortest. Groups larger than `--max-group-size` (10)
   are flagged `needs_review` and not applied.
5. `--apply` calls `rag.amerge_entities(sources, target)` group by group (inside
   LightRAG's admin write gate) and logs one JSON line per group; a rerun skips
   what is done.

A dry run needs no LLM and no embedding model (only the dimension, read from
`vdb_entities.json` or `--embedding-dim` / `EMBEDDING_DIM`). `--apply` needs the
real embedding function, because a merge re-embeds the merged entity: on
lightrag-hku >= 1.5 it is built from `EMBEDDING_*` in `.env` (install
`lightrag-hku[api]`), otherwise pass `--embedding-func package.module:factory`.
Storage backends follow LightRAG's `LIGHTRAG_*_STORAGE` variables.

From Python, with your own `LightRAG` (any backend):

```python
from emeans_lightrag import DedupConfig, apply_plan, plan_dedup

plan = await plan_dedup(rag, DedupConfig(threshold=0.92))
plan.write_csv("plan.csv")
await apply_plan(rag, plan, "dedup_log.jsonl")
```

Full tool documentation (safety, residues, limits):
[docs/README_ENTITY_DEDUP.md](docs/README_ENTITY_DEDUP.md).

## Diversity reranker

```python
from lightrag import LightRAG, QueryParam
from emeans_lightrag import EmeansDiversityReranker

reranker = EmeansDiversityReranker(embedding_func)          # the same embedding_func LightRAG uses
rag = LightRAG(..., embedding_func=embedding_func, rerank_model_func=reranker)
await rag.aquery("...", param=QueryParam(mode="mix", enable_rerank=True))
```

- LightRAG passes only texts to the hook, so the chunks are re-embedded (cached
  by text hash, query embedded with `context="query"`).
- Relevance: cosine(query, chunk) clipped to [0, 1], or the scores of a wrapped
  reranker (`base_rerank_func=cohere_rerank`, ...). LightRAG re-sorts by that
  score and applies `min_rerank_score` to it.
- Clusters per call: `top_n` when LightRAG passes it, else `n / cluster_size`.
  The best `per_cluster` chunk(s) of each cluster are returned; the rest are
  dropped.
- Clustering runs on the CPU by default: a query has tens of candidates, where
  a GPU brings nothing.

See [examples/](examples/).

## Performance

Blocking step of `dedup` (`benchmarks/bench_blocking.py`): synthetic 768-d
unit vectors in topics (same-topic cosine ~0.5), 2 % planted near-duplicates
with cosine 0.90-0.995, threshold 0.92, `k = n/50`, 2 neighbor clusters.
Wall-clock seconds on an AMD RX 9060 XT (gfx1200, ROCm 10.1, torch 2.14,
emeans-rocm 0.2.11, Triton assignment) and its host CPU. "total" = clustering
+ candidate verification. Recall against exhaustive search on 2 000 sampled
rows. Raw data: [benchmarks/results/](benchmarks/results/).

| entities | e-means GPU cluster / total | e-means CPU total | sklearn MiniBatchKMeans total | exhaustive CPU | exhaustive GPU |
|---:|---:|---:|---:|---:|---:|
| 10 000 | 0.04 / **0.09** | 1.1 | 2.5 | 0.35 | 0.04 |
| 50 000 | 0.11 / **0.41** | 3.6 | 15.0 | 8.5 | 0.68 |
| 200 000 | 0.47 / **1.97** | 32.3 | 60.1 (recall 0.947) | ~136 (est.) | 10.8 |
| 500 000 | 1.59 / **7.03** | 171.3 | – | ~842 (est.) | 68.0 |

e-means recall was 1.000 at every size, CPU and GPU. Exhaustive CPU above 50 000
is extrapolated quadratically from the 50 000 run.

Where the GPU stops mattering, honestly:

- **Below ~10 000 entities, do not bother with blocking on a CPU**: one exhaustive
  matrix product (`--k 1`) is faster than clustering. Most LightRAG graphs built
  from a few hundred documents are in this range, and there the value of the
  tool is the review/merge workflow, not speed.
- **Up to ~50 000 entities a GPU brute-force search is as fast as blocking**;
  blocking pays off on the GPU from ~200 000 entities (5x at 200k, 10x at 500k).
- **For the clustering itself, e-means on the GPU is 25x (10k) to 90x (500k)
  faster than e-means on the CPU** (0.47 s vs 27 s at 200k); on the CPU,
  e-means is 2x-4x faster than sklearn's MiniBatchKMeans, at equal or better recall.
- The diversity reranker clusters tens of chunks per query: CPU, always.

## Development

```bash
uv venv && uv pip install -e . pytest pytest-asyncio ruff scikit-learn "faiss-cpu>=1.16"
pytest            # offline; builds a real LightRAG working dir with a hashed-trigram embedding, no LLM
ruff check src tests
```

GPU tests (`tests/test_gpu.py`, marker `gpu`) skip unless torch sees a GPU.

## License

MIT. e-means is © Meta Platforms, Inc. and affiliates (MIT), the ROCm port is
[ogaude/e-means-rocm](https://github.com/ogaude/e-means-rocm) (MIT).
