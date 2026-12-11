# emeans-lightrag

[e-means](https://github.com/ogaude/e-means-rocm) for [LightRAG](https://github.com/HKUDS/LightRAG).
e-means is Meta FAIR's mini-batch k-means
([paper](https://arxiv.org/abs/2611.09501)), shipped in faiss as `contrib/e_means`.
This package adds:

- **Entity deduplication.** LightRAG merges entities only when their normalized
  names are equal, so "OpenAI", "Open AI" and "OpenAI Inc" stay three nodes. This
  tool proposes merge groups from embeddings of the entity names (or, with
  `--vectors stored`, the entity vectors LightRAG already stores),
  writes a reviewable plan, and applies it through LightRAG's own
  `amerge_entities`.
- **Diversity reranker.** `EmeansDiversityReranker` plugs into LightRAG's
  `rerank_model_func`, clusters the
  retrieved chunks and keeps the most relevant chunk per cluster, so repeated
  passages do not fill the context window.

Status: alpha (0.1.0). See also my other
[e-means repositories](https://github.com/ogaude?tab=repositories&q=e-means).

Personal project, MIT. Not affiliated with HKUDS or Meta. The entity-dedup part is
laid out to become a `lightrag/tools/` contribution later.

## Install

```bash
pip install emeans-lightrag                 # e-means on the CPU
```

Clustering and similarity products come from
[emeans-core](https://pypi.org/project/emeans-core/), which installs faiss-cpu.

GPU (AMD ROCm or NVIDIA): install a GPU build of PyTorch **first**, then the
`gpu` extra (it installs `emeans-core[rocm]`). torch is deliberately not a dependency: pip would
otherwise replace a ROCm torch with the default CUDA wheel.

```bash
# AMD RX 9000 (gfx1200), ROCm 10.1 -- see the e-means-rocm README for other GPUs
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.14.0+rocm10.1.0"
pip install "emeans-lightrag[gpu]"
```

Requires Python >= 3.11 and `lightrag-hku >= 1.4.10` (the test suite passes with 1.4.10, 1.4.16 and 1.5.8; 1.4.9 does not declare its `httpx` dependency).

| Backend | When `auto` picks it | Library |
|---|---|---|
| `gpu` | torch sees a GPU | `emeans_core.fit` (GPU, bf16 training) |
| `cpu` | no GPU | `emeans_core.fit` (faiss e-means) |
| `sklearn` | never (benchmark baseline) | `MiniBatchKMeans` |

## Entity deduplication

```bash
# 1. Plan (dry run, read-only): JSON plan + CSV for review
emeans-lightrag dedup --working-dir ./rag_storage --threshold 0.95 --out plan.json --csv plan.csv

# 2. Apply exactly what you reviewed; resumable through the log
emeans-lightrag dedup --working-dir ./rag_storage --apply --from-report plan.json --log dedup_log.jsonl

# 3. Optional: justify the cluster count with measured blocking recall
emeans-lightrag recall --working-dir ./rag_storage --cluster-sizes 10,25,50,100 --neighbor-clusters 0,1,2
```

How it works:

1. Read every entity name (`iter_labels`, or `get_all_labels` on older
   backends), its type and chunk references. Works with any LightRAG storage
   backend. Embed each **name** once with the rag's embedding function
   (`--vectors names`, the default; cached with `--name-cache file.npz`).
2. **Blocking:** cluster the vectors with e-means into `k = n / 10` clusters
   (`--cluster-size`, `--k`); compare each entity only with its own cluster and
   its 2 nearest other clusters (`--neighbor-clusters`), which catches pairs on
   a cluster boundary.
3. Keep pairs whose exact cosine is `>= --threshold` (default 0.95, measured
   on bge-m3 names; other models need their own, see Performance), never across
   `entity_type` (unless `--cross-type`).
4. Group the connected entities (`emeans_core.connected_pairs`). The name kept is the one with the most chunk
   references, then the shortest. Groups larger than `--max-group-size` (10)
   are flagged `needs_review` and not applied. The plan lists every pair of the
   groups it applies; a `needs_review` group lists each member's most similar
   pair (`pairs_complete: false`), with min/max similarity over all its pairs.
   The search is `emeans_core.connected_pairs` (0.2.6 and later), and memory
   stays linear in the number of entities: with 8 000 near-identical names
   among 40 000 (synthetic 64-d vectors, CPU, 1.1 M pairs), the process peaks
   at 260 MB in 1.1 s, against 872 MB and 2.3 s when every pair is kept
   ([pile_memory_cpu_core026.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/pile_memory_cpu_core026.log)).
5. `--apply` calls `rag.amerge_entities(sources, target)` group by group (inside
   LightRAG's admin write gate on lightrag-hku 1.5 and later) and logs one JSON line per group; a rerun skips
   the groups already done or skipped.

Why names and not the stored vectors: LightRAG embeds an entity as name +
description, and the two ends of an extracted relation often get the same
description. On a real graph (below) 55 % of the pairs above 0.88 had
identical descriptions (393 of 714, in a 5-epoch plan of 2026-12-02), e.g. "Quarks" ~ "Gluons" at 0.975. `--vectors stored`
is still available: it needs no embedding model at all (only the dimension,
read from `vdb_entities.json` or `--embedding-dim` / `EMBEDDING_DIM`).

Names can be embedded with another model than the graph's
(`--name-embedding-func package.module:factory`, any dimension); the graph's own
embedding function is then only needed for `--apply`. Thresholds are
model-specific: calibrate one per model.

No LLM is ever called. The name mode and `--apply` need the real embedding
function (a merge re-embeds the merged entity): on
lightrag-hku >= 1.5 it is built from `EMBEDDING_*` in `.env` (install
`lightrag-hku[api]`), otherwise pass `--embedding-func package.module:factory`.
Storage backends follow LightRAG's `LIGHTRAG_*_STORAGE` variables.

From Python, with your own `LightRAG` (any backend):

```python
from emeans_lightrag import DedupConfig, apply_plan, plan_dedup

plan = await plan_dedup(rag, DedupConfig(threshold=0.95))
plan.write_csv("plan.csv")
await apply_plan(rag, plan, "dedup_log.jsonl")
```

Operator guide (threshold, safety, limits), as prepared for upstream; its
banner lists where this package differs:
[docs/README_ENTITY_DEDUP.md](https://github.com/ogaude/emeans-lightrag/blob/main/docs/README_ENTITY_DEDUP.md).

## Diversity reranker

```python
from lightrag import LightRAG, QueryParam
from emeans_lightrag import EmeansDiversityReranker

reranker = EmeansDiversityReranker(embedding_func)  # the same embedding_func LightRAG uses
rag = LightRAG(..., embedding_func=embedding_func, rerank_model_func=reranker)
await rag.aquery("...", param=QueryParam(mode="mix", enable_rerank=True))
```

- LightRAG passes only texts to the hook, so the chunks are re-embedded (cached
  by text hash, query embedded with `context="query"`).
- Relevance: cosine(query, chunk) clipped to [0, 1], or the scores of a wrapped
  reranker (`base_rerank_func=cohere_rerank`, ...). LightRAG applies
  `min_rerank_score` to that score (and from 1.5 re-sorts by it; results come
  best first either way).
- Clusters per call: `top_n` when LightRAG passes it, else `n / cluster_size`.
  The best `per_cluster` chunk(s) of each cluster are returned; the rest are
  dropped.
- Clustering runs on the CPU by default: a query has tens of candidates, where
  a GPU brings nothing.

**Measured result: it did not help in our test** (see Performance, section 2,
which depends on the models used). Treat it as an experiment, not a default.

See [examples/](https://github.com/ogaude/emeans-lightrag/tree/main/examples/).

## Performance

Results come in two kinds, kept apart on purpose:

1. **Model-independent** (headline): speed and blocking recall. These measure
   the clustering and search, not the quality of any LLM or embedding model.
2. **Model-dependent** (indicative only): duplicate counts, merge precision,
   thresholds and the reranker's effect on answers. These were measured with a
   *small local model* (9B parameters, 8-bit) and depend on it; the full setup
   is given so they can be reproduced or redone with other models.

### 1. Model-independent results

#### Blocking speed

Blocking step of `dedup` (`benchmarks/bench_blocking.py`) with the current
defaults: `k = n / 10`, 3 e-means epochs, 2 neighbor clusters, threshold 0.95.
Synthetic 768-d unit vectors in topics (same-topic cosine ~0.5), 2 % planted
near-duplicates with cosine 0.90-0.995. Wall-clock seconds, warm, on an AMD
RX 9060 XT (gfx1200, ROCm 10.1, torch 2.14, emeans-rocm 0.2.11, Triton
assignment) and its host CPU. "total" = clustering + choosing neighbor clusters
+ exact verification of the candidate pairs. Recall against exhaustive search
on 2 000 sampled rows. GPU columns: [v4](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/blocking_rx9060xt_v4_fp16probe.json);
CPU columns: [v3](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/blocking_rx9060xt_v3_batched.json) (the
v4 change is GPU-only).

| entities | e-means GPU cluster / total | e-means CPU cluster / total | exhaustive CPU | exhaustive GPU |
|---:|---:|---:|---:|---:|
| 10 000 | 0.05 / **0.20**¹ | 1.4 / 1.6 | 0.35 | 0.04² |
| 50 000 | 0.15 / **0.32** | 5.6 / 7.3 | 8.5 | 0.67 |
| 200 000 | 0.80 / **1.66** | 66 / 88 | ~137 (est.) | 10.4 |
| 500 000 | 3.3 / **6.4** | 387 / 514 | ~850 (est.) | 66.0 |

¹ From v3 (v4 gave 0.63 s, with GPU warm-up at that size). ² From
[the first benchmark](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/blocking_rx9060xt.json) (threshold 0.92), for the same reason.

CPU columns use emeans-rocm's CPU path. With `faiss.contrib.e_means` (faiss
1.16, the library the upstream port uses) the CPU totals were 0.61 / 6.9 / 101 s
at 10 000 / 50 000 / 200 000 against 0.39 / 8.4 / ~135 s exhaustive
([blocking_cpu_faiss_emeans.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/blocking_cpu_faiss_emeans.json)).
On a CPU, blocking beats all pairs by only 1.2-1.7x from 50 000 entities on,
and is slower at 10 000: with `k = n / 10` the
clustering itself grows about quadratically. The large gain is on the GPU.

Recall was 1.000 at every size, CPU and GPU. Exhaustive CPU above 50 000 is
extrapolated quadratically from timing the first 50 000 rows of each size. Exhaustive GPU at 10 000 is
from the first benchmark (later runs include GPU warm-up at that size); the
GPU total at 10 000 is from v3 for the same reason (v4 gave 0.63 s, warm-up).
For sklearn's MiniBatchKMeans at equal passes over the data, see the epochs
table below.

How the GPU total at 500 000 went from 18.1 s to 6.4 s, each step recorded in
[benchmarks/results/](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/README.md):

| version | change | GPU total at 200k / 500k |
|---|---|---:|
| v2 | defaults `k = n/10`, 3 epochs; one small matrix product per cluster, in a Python loop | 3.5 / 18.1 s |
| v3 | clusters sorted by size, padded and verified with one batched product per group | 2.5 / 12.4 s |
| v4 | nearest neighbor clusters scored in float16 (argmax, not topk); verification stays float32 | **1.66 / 6.4 s** |

Profile of v4 at 500 000 ([profile_500k_v4.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v4.log)):
e-means clustering 3.3 s (51 %), choosing neighbor clusters 1.6 s (25 %),
building the per-cluster lists 0.6 s, normalizing 0.6 s, exact verification
of 19.3 M candidate pairs 0.3 s. Choosing neighbors in float16 picks the same
nearest cluster for every row and the same 3 nearest for 99.95 % of rows
(near-ties), [probe_variants_500k.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/probe_variants_500k.log)
(output only; the inline script that produced it was not kept);
it only decides which pairs are checked, so recall is the measure, and it
stayed 1.000.

Verification stays float32 even when the process running the tool lets torch
use TF32 or bf16 for float32 products (`torch.set_float32_matmul_precision`,
`allow_tf32`, `fp32_precision`): those keep 10 (TF32) or 7 (bf16) mantissa
bits of each input instead of 23, enough to move a pair across 0.95. Both
search paths recompute on the CPU every similarity the GPU puts at threshold -
0.02 or above, and do not change the setting; the search that returns every
pair (`recall`) also logs one warning. At 500 000 the verification step took
0.29 s at the default precision and 0.33 s with `high` requested, with the
same 6 026 pairs ([v6 logs](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v6_highest.log),
[high](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v6_high.log)). The RX 9060 XT ignores
the TF32 request, so this measures the extra check only. The GPU times in this
section use the search that returns every pair (`blocked_pairs`, as `recall`
does); `dedup` streams the same comparisons into groups instead (timed at 500 000
below, through `emeans_core.connected_pairs`). If the GPU
verification fails (out of memory, driver error), it warns and is redone on
the CPU. The vectors are copied to the GPU whole when they take at most a
quarter of the free GPU memory (or at most 64 MB), on both paths (`recall`, and
`dedup` through `connected_pairs`), otherwise block by block.

These tables predate the move to emeans-core. With it (emeans-core 0.2.0), the
same profile at 500 000 takes 6.1 s with the same 6 026 pairs
([v7](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v7_core.log)). All of these GPU times,
v7 included, called the e-means engine directly for the clustering. It now goes
through `emeans_core.fit` with bf16 training and keeps the labels of the last
training pass (`labels="train"`, emeans-core 0.2.2 and later) instead of
labelling the rows again in float32: 2.6 s against 8.7 s at 500 000 on
emeans-core 0.2.5, and 0.56 s against 1.54 s at 200 000 on 0.2.4 (median of 3
seeds). With 2 neighbor clusters (the default) the blocked search found every
planted pair at or above 0.95 either way; with none, the training labels missed
499 of 18 078 against 36 at 500 000
([train_labels_500k_gpu_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/train_labels_500k_gpu_core025.log),
[200 000](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/train_labels_200k_gpu.log)). On emeans-core 0.2.4 the
whole profile at 500 000 takes 5.9 s, with the same 6 026 pairs
([v8](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v8_train_labels.log)), and 5.6 s since the
rows are normalised once instead of a second time inside the clustering
([v9](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v9_single_normalize.log)), and 5.0 s with
the per-cluster row lists built 3.6 times faster (both also on 0.2.4) (0.20 s against 0.71 s)
([v10](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v10_cluster_lists.log)), still 5.0 s on
emeans-core 0.2.5, whose neighbor-cluster lookup on ROCm ranks by float64
products at float16 cost (1.31 s)
([v11](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v11_core025.log)). The search that keeps
groups instead of every pair now calls `emeans_core.connected_pairs`: 2.82 s
against 2.62 s for this package's former scan (commit fe81281), same groups
and pairs, at 500 000
([connected_pairs_500k_gpu_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/connected_pairs_500k_gpu_core025.log)),
and on a pile of 9 000 near-identical rows among 18 000 (64-d, 4 clusters,
1 neighbor cluster, peak memory of the process) 1.19 s and 231 MB
against 2.45 s and 500 MB on the CPU, 0.73 s against 1.25 s on the GPU
([CPU](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dense_pile_cpu_core025_switched.log) against
[before](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dense_pile_cpu_core025_before.log),
[GPU](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dense_pile_gpu_core025_switched.log) against
[before](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dense_pile_gpu_core025_before.log)). A row is
compared in its own cluster and the nearest clusters other than it, as
`connected_pairs` picks them; with training labels and 2 neighbor clusters no
planted pair was missed (0 of 18 078,
[train_labels_500k_gpu_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/train_labels_500k_gpu_core025.log)).

On emeans-core 0.2.6 the rows are normalised once for the whole search
(`connected_pairs(unit_rows=True)`), and the search that returns every pair gets
its neighbor clusters from `emeans_core.find_probes`. Against the previous commit
(a2dfb40) on the same 0.2.6, at 500 000 rows on the GPU with the clustering not
timed, the search `dedup` uses went from 3.41 s to 3.13 s, and the one `recall`
uses from 2.47 s to 2.74 s: it is slower (median of 4 processes each, alternating;
the pairs and comparison counts are identical,
[compare_versions_500k_gpu_core026.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/compare_versions_500k_gpu_core026.log)).
The whole profile takes 5.3 s; its neighbor step (1.67 s) now also leaves out each
row's own cluster, which v11 did not time
([v12](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/profile_500k_v12_core026.log)).
The pile of 9 000 rows takes 1.20 s and 226 MB on the CPU and 0.76 s on the GPU
([CPU](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dense_pile_cpu_core026.log),
[GPU](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dense_pile_gpu_core026.log)).

On the CPU `emeans_core.fit` took 7.6 s against 7.0 s for a direct call at 50 000,
on emeans-core 0.2.0 ([core_fit_50k_cpu.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/core_fit_50k_cpu.log)).

The first defaults (`k = n / 50`, per-cluster loop) took 7.0 s at 500 000 in
[the first run](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/blocking_rx9060xt.json), which used threshold
0.92 and did not record its epoch count, so it is not a like-for-like
comparison. On the real graph, 50 entities per cluster miss 1.9 % of the
duplicate pairs (recall 0.981, below).

Where the GPU stops mattering, honestly:

- **Below ~10 000 entities, do not bother with blocking on a CPU**: one exhaustive
  matrix product (`--k 1`) is faster than clustering. Most LightRAG graphs built
  from a few hundred documents are in this range, and there the value of the
  tool is the review/merge workflow, not speed.
- **Up to ~50 000 entities a GPU brute-force search is about as fast as
  blocking** (0.67 s vs 0.32 s); blocking pays off on the GPU from ~200 000
  entities (6x at 200k, 10x at 500k).
- **For the clustering itself, e-means on the GPU is 30x (10k) to 118x (500k)
  faster than e-means on the CPU** (3.27 s vs 386.6 s at 500k); the whole
  blocked search is 50x (200k) to 80x (500k) faster on the GPU. These ratios
  predate GPU clustering through `emeans_core.fit` (see above).
- The diversity reranker clusters tens of chunks per query: CPU, always.

#### e-means epochs vs k-means iterations

e-means updates centroids with mini-batches and a step-size schedule, so it
needs few passes over the data. [bench_epochs.py](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/bench_epochs.py)
clusters with the dedup defaults (`k = n / 10`, spherical; threshold 0.90 on the
real names, 0.92 on the synthetic sets, recall on a 2 000-row sample) and reports cluster
tightness (mean cosine between each vector and its centroid, higher is better)
and blocking recall with 0 neighbor clusters (only pairs that land in the
*same* cluster count; the most sensitive measure). Recorded on 2026-12-02,
before emeans-core (e-means called directly); the real-name recall here is over
the 277 true pairs touching a 2 000-row sample, across entity types, not the 316
of the recall section below. Same GPU and host as above;
clustering time only, warm
([epochs_rx9060xt.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/epochs_rx9060xt.json)).

| data | method | steps | time | tightness | same-cluster recall |
|---|---|---:|---:|---:|---:|
| 7 633 real names | e-means GPU | 2 epochs | 0.04 s | **0.777** | 0.928 |
| | e-means GPU | 3 epochs | 0.03 s | **0.781** | 0.931 |
| | k-means GPU (Lloyd) | 25 iterations | 0.10 s | 0.774 | 0.939 |
| | sklearn MiniBatchKMeans | 25 epochs | 0.93 s | 0.770 | 0.931 |
| 50 000 synthetic | e-means GPU | 3 epochs | 0.09 s | **0.744** | 1.000 |
| | e-means CPU | 3 epochs | 5.9 s | **0.744** | 1.000 |
| | k-means CPU (faiss) | 25 iterations | 5.4 s | 0.744 | 1.000 |
| | sklearn MiniBatchKMeans | 25 epochs | 20.0 s | 0.738 | 1.000 |
| 500 000 synthetic | e-means GPU | 2 epochs | **1.8 s** | 0.744 | 1.000 |
| | e-means GPU | 3 epochs | 2.6 s | 0.744 | 1.000 |
| | k-means GPU (Lloyd) | 5 iterations | 31.5 s | 0.744 | 0.985 |
| | k-means GPU (Lloyd) | 25 iterations | 136.8 s | 0.744 | 0.985 |

- **2-3 e-means epochs reach the tightness of k-means run to convergence**,
  and on the real names they exceed it (Lloyd stops improving after about 10
  iterations at 0.774). One epoch is not enough: same-cluster recall drops to
  0.68-0.92. Hence the default of **3 epochs** (`--epochs`), down from 5: on
  the GPU at 50 000 to 500 000 synthetic vectors, clustering is 1.5-1.7x faster
  with the same recall. On the 7 633 real names it is not: clustering takes
  0.03 s either way, and same-cluster recall was 0.931 at 3 epochs against
  0.971 at 5 (with 2 neighbor clusters, 0.993 against 0.996).
- With the default 2 neighbor clusters, recall was 0.986-1.000 for every method
  and step count at or above 2: the neighbors absorb clustering differences.
  What e-means buys is speed, not more duplicates found.
- Read the GPU k-means times with care: it is a plain torch Lloyd loop (full
  score matrix, argmax), while e-means uses fused Triton kernels, so part of
  the 50x gap at 500 000 is implementation, not algorithm. The comparison
  that does not depend on implementation is the number of passes: k-means
  reached its plateau after 5 (synthetic) to 10 (real) full passes, e-means
  after 2-3. faiss's CPU k-means (optimized) and e-means CPU take about the
  same time at 50 000.

#### Blocking recall on a real graph

Recall is measured against an exhaustive search over the *same* vectors, so it
describes the blocking, not the embedding model; another model would move the
figures slightly, not the conclusion. 7 633 entity names from the corpus in
section 2, threshold 0.90, 316 true pairs, the defaults (3 epochs, 2 neighbor
clusters), on the CPU with emeans-core 0.2.5
([recall_mix_names_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_mix_names_core025.log);
the same on [0.2.6](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_mix_names_core026.log)):

| entities per cluster | neighbor clusters | recall | comparisons vs exhaustive |
|---:|---:|---:|---:|
| 10 | 0 | 0.918 | 0.5 % |
| 10 | 2 | **0.994** | 1.6 % |
| 50 | 2 | 0.981 | 7.4 % |
| 200 | 2 | 0.991 | 23 % |

Small clusters plus 2 neighbors give the best recall at the lowest cost (2 of
316 pairs missed), hence the default `cluster_size=10`. The same sweep recorded
on 2026-12-02, before the move to emeans-core (`faiss.contrib.e_means` called
directly; a row compared in its own cluster plus its 3 nearest, instead of its
own plus the 2 nearest others), gave 0.997 (1 missed) for that setting
([recall_mix_names_3ep.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_mix_names_3ep.json)),
and all 316 with 5 epochs ([recall_mix_names.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_mix_names.json)).
What moved the default seed: at seed 1234, faiss's e-means misses 1 pair on rows
normalised by a plain division and 2 on rows from core's `l2_normalize` (they
differ in the last bits), with either neighbor rule and either label kind; the
normalisation was compared at that seed only. Over seeds 1 to 20 the misses range
from 0 to 3: on the same `l2_normalize` rows and neighbor rule, `emeans_core.fit`
(whose CPU engine is the same faiss e-means) misses 1.25 on average against 1.30
for faiss's e-means called directly, equal on 19 of 20 seeds
([recall_seeds_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_seeds_core025.log)).
With a second embedding model (embeddinggemma-2, section 2) the defaults found
all 444 pairs at its working threshold 0.97
([recall_mix_names_gemma_0.97_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_mix_names_gemma_0.97_core025.log)).
One caveat: recall drops when the threshold falls in the dense part of a
model's similarity distribution. With embeddinggemma at 0.90, where 9 179
pairs qualify (mostly unrelated names), the defaults reach only 0.891
([recall_mix_names_gemma_0.90_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/recall_mix_names_gemma_0.90_core025.log)).
Such a threshold is useless for dedup anyway, but run `recall` when you
change models. A dry run at the defaults spends about 1.3 s in its stages on
the CPU (median of 3, [dry_run_timing_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/dry_run_timing_core025.log)).

### 2. Model-dependent results (small local model, indicative only)

> **Read these numbers as one data point, not as a property of the tool.**
> Everything below depends on the extraction LLM (which entities exist, how
> noisy they are, how descriptions are written) and on the embedding model
> (how similarity scores are spread, so which threshold is safe). A 9B model
> at 8-bit produces a noisier graph than a large hosted model: relation verbs
> extracted as entities ("married to", "Is"), many `UNKNOWN` types, and
> descriptions copied between the two ends of a relation. The same model also
> judges the QA answers. Redo these measurements with your own models before
> relying on a threshold.

#### Setup

| | |
|---|---|
| Corpus | [UltraDomain](https://huggingface.co/datasets/TommyChien/UltraDomain) `mix.jsonl`, first 20 unique documents (`ud-mix-000` to `019`), 161 chunks |
| LightRAG | lightrag-hku 1.5.8 (installed in the run environment; not logged by the runs), file storages (JSON KV, NanoVectorDB, NetworkX); chunks of 1 200 tokens, overlap 100; `llm_model_max_async=4`, `max_parallel_insert=2`; LLM response cache on for ingestion, off for QA |
| Extraction / answer / judge LLM | Qwen3.5-9B, GGUF `Q8_0` (9.8 GB) |
| Embedding model | bge-m3, GGUF `f16`, 1 024-d, CLS pooling, used for chunks, entities, entity names and the reranker |
| GPU | AMD Radeon RX 9060 XT 16 GB (gfx1200), all layers offloaded |
| Chat server | llama.cpp `llama-server` 1.1.0-dev, commit `35002c6ef` (from `benchmarks/serve_local.sh`; the run did not log it), Unsloth ROCm build (bundles its own HIP runtime); `-ngl 99 -c 98304 -np 4 -fa on --jinja --reasoning-budget 0`: 4 parallel slots of 24 576 tokens, flash attention, the model's Jinja chat template, thinking disabled |
| Embedding server | llama.cpp `llama-server`; `serve_local.sh` defaults to the same Unsloth build as the chat server, but which binary served this run was not logged; `-ngl 99 -c 8192 -b 8192 -ub 8192 --embedding --pooling cls` |
| Sampling | llama-server defaults; LightRAG sends no temperature. Output capped at 4 096 tokens per call (`BENCH_LLM_MAX_TOKENS`); without the cap the model sometimes looped on LaTeX-heavy chunks (over 12 000 tokens: 12 445 in one call), so capped outputs are truncated: 112 of the 595 generations in the chat server log stopped at the cap ([logs/llama_chat_mix.log.gz](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/logs/llama_chat_mix.log.gz)) |
| Throughput | not benchmarked; the chat server log shows about 24 tokens/s per slot (median, generations over 500 tokens) with 4 slots busy. Ingestion: part 2 took 2.2 h (8 053 s, [logs/ingest_mix_part2.log.gz](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/logs/ingest_mix_part2.log.gz)); part 1, interrupted, was not timed |
| QA settings | `mode=mix`, `chunk_top_k=20`, `max_total_tokens=16000` (the default 30 000 does not fit a 24 576-token slot) |

Commands: `benchmarks/serve_local.sh chat|embed`, `benchmarks/ingest_ultradomain.py`,
`emeans-lightrag dedup/recall --embedding-func local_llm:make_embedding_func`
(with `PYTHONPATH=benchmarks`), `benchmarks/sample_merges.py`,
`benchmarks/eval_rerank_qa.py`.

#### Duplicates found

The graph has **7 633 entities**. Merges proposed with name vectors, the
defaults, emeans-core 0.2.5 ([plans/plan_mix_names_*_core025.json.gz](https://github.com/ogaude/emeans-lightrag/tree/main/benchmarks/results/plans/),
[plans_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/plans_core025.log); the same plans on 0.2.6,
[plans_core026.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/plans_core026.log); the 3-epoch plans of
2026-12-02, before emeans-core, proposed 418 and 286 at 0.88 and 0.90,
[plans_3ep.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/plans_3ep.log)):

| threshold | merges proposed |
|---:|---:|
| 0.88 | 416 |
| 0.90 | 285 |
| 0.92 | 186 |
| 0.95 | 88 |

With the stored name + description vectors instead (a 5-epoch plan, the
default of the time), 393 of the 714 pairs above 0.88 (55 %) had identical descriptions ("Quarks" ~ "Gluons" at 0.975;
[name_vs_stored_stats.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/name_vs_stored_stats.json)),
which is why
names are compared by default. How often this happens depends on the
extraction model.

#### Merge precision

100 merges drawn from the 0.88 plan of 2026-12-02 (5 epochs), stratified by similarity
([merge_sample_mix.csv](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/merge_sample_mix.csv)). Labels
(`label` column: `1` same thing, `0` different, `?` cannot tell) were set in
one pass, from the names and graph descriptions; they were not independently checked. `?` is mostly
relation verbs extracted as entities, such as "married to" / "married"):

| bge-m3 name similarity | merges correct (excluding `?`) |
|---|---:|
| 0.88-0.90 | 7/16 (44 %) |
| 0.90-0.92 | 7/15 (47 %) |
| 0.92-0.95 | 17/21 (81 %) |
| >= 0.95 | 31/34 (91 %) |

Typical errors are numbered siblings (TABREF10/11, FIG 1/FIG 14, World War
I/II, Minor/Major League Baseball) and part-of pairs (ESPN America -> ESPN).
For bge-m3 this suggests 0.95 (the default) for unattended merges and reviewing the CSV
below it. Another embedding model spreads similarities differently (next
section), so calibrate the threshold on a sample of your own.

#### A second embedding model

To see which of these conclusions depend on bge-m3, the entity names of the
same graph were embedded with **embeddinggemma-2** (GGUF `Q8_0`, 768-d, the
model's `task: sentence similarity | query: ` prompt, same Unsloth
`llama-server` build (the script's default; not logged), `-ngl 99 -c 8192 -b 8192 -ub 8192 --embedding`; served by
`benchmarks/serve_local.sh embed2`, factory `local_llm:make_gemma_embedding_func`,
passed with `--name-embedding-func`). Nothing had to be re-ingested.

Thresholds do not transfer between models. Two *random* entity names score a
median cosine of 0.35 with bge-m3 but 0.80 with embeddinggemma and its prompt
(20 000 random pairs, [name_vs_stored_stats.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/name_vs_stored_stats.json)). So the models are compared at a similar number of proposed
merges, not at the same threshold. Sample precision, labelled the same way (as
above; the samples are stratified by similarity, so the rows above a
threshold are an approximation of the plan at that threshold;
[merge_sample_mix_gemma.csv](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/merge_sample_mix_gemma.csv)):

| model | threshold | merges proposed (5-epoch plans of 2026-12-02) | sample correct (excl. `?`) |
|---|---:|---:|---:|
| bge-m3 | 0.88 | 420 | 62/86 (72 %) |
| bge-m3 | 0.92 | 186 | 48/55 (87 %) |
| bge-m3 | 0.95 | 88 | 31/34 (91 %) |
| embeddinggemma-2 | 0.97 | 388 | 65/84 (77 %) |
| embeddinggemma-2 | 0.98 | 240 | 52/58 (90 %) |
| embeddinggemma-2 | 0.985 | 178 | 40/42 (95 %) |
| embeddinggemma-2 | 0.99 | 119 | 28/29 (97 %) |

The samples and counts are from the 5-epoch plans of 2026-12-02, before
emeans-core. On emeans-core 0.2.5 (3 epochs) the same thresholds propose 416
merges (bge-m3 0.88) and 388 (embeddinggemma-2 0.97), and the same counts at the
other thresholds
([plans_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/plans_core025.log)); the samples were not
labelled again.

Only 55-67 % of the bge-m3 merges (same source into the same target) are also
proposed by embeddinggemma (bge-m3 0.88/0.92/0.95 against embeddinggemma
0.97/0.98/0.985; 57-69 % counting any two names that share a group;
[merge_overlap_mix_core025.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/merge_overlap_mix_core025.log),
54-67 % in the 3-epoch plans of 2026-12-02, [merge_overlap_mix.log](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/merge_overlap_mix.log)). At a comparable number of merges
embeddinggemma was somewhat more precise here, on small samples
labelled in one pass. The error types are the same with both: numbered or ordinal siblings
(Humphrey (V)/(VI), Tom Baker 1930s/1960s pitcher, Antenucci15a/e) and
part-of or variant names (LSTM-CNN-CRF -> LSTM-CRF, a series vs one of its
albums).

What carries over to other models, and what does not:

- **Carries over:** compare names rather than stored vectors; blocking with
  small clusters and 2 neighbors kept recall at 0.994-1.000 (measured at
  0.90 for bge-m3 and 0.97 for embeddinggemma-2);
  names alone cannot separate numbered siblings, so pairs near the threshold
  need review (or a check of their descriptions).
- **Does not carry over:** the threshold itself (0.95 for bge-m3 at 91 % precision,
  0.98 for embeddinggemma-2 at 90 %), merge counts and precision
  percentages. Calibrate on a labelled sample of your own graph with your
  own models.

#### Diversity reranker, answer quality

The 45 UltraDomain questions about those 20 documents, each answered twice by
the same LightRAG: once without any reranker, once with `EmeansDiversityReranker`
(relevance = bge-m3 query/chunk cosine; no reranking model such as a
cross-encoder was used). The same Qwen3.5-9B judges whether the answer states
the reference answer (yes/no)
([rerank_qa_mix.json](https://github.com/ogaude/emeans-lightrag/blob/main/benchmarks/results/rerank_qa_mix.json)).

| | judge accuracy | token F1 | median query time | median rerank time |
|---|---:|---:|---:|---:|
| baseline | **43/45 (96 %)** | 0.172 | 32.5 s | – |
| with reranker | 38/45 (84 %) | 0.188 | 32.1 s | 0.07 s |

Per question: 1 win, 6 losses, 38 ties. At least two of the losses
(The Cleveland Show, Runge-Kutta) read as correct answers marked wrong by the
judge, so the true gap is smaller, but there is no gain. The reranker keeps
about half the chunks (859 of 1 697); with a baseline already at 96 %, dropping
chunks can only lose facts. Its cost is negligible (70 ms, embeddings cached).

Limits of this test: 45 questions is a small sample; the judge is the answering
model; the baseline is near the ceiling. Not tested: a real reranking model
(e.g. bge-reranker-v2-m3) with and without the diversity step, which is the
realistic use (`base_rerank_func=`). Conclusion: **no measured benefit here**.

## Development

```bash
uv venv && uv pip install -e . pytest pytest-asyncio ruff scikit-learn "faiss-cpu>=1.16"
pytest            # offline; builds a real LightRAG working dir with a hashed-trigram embedding, no LLM
ruff check src tests
```

GPU tests (marker `gpu`) skip unless torch sees a GPU.
`tests/test_gpu_precision.py` skips without torch; its TF32 and bf16 tests,
which round the inputs' mantissas, also need a GPU.

## License

MIT. e-means is © Meta Platforms, Inc. and affiliates (MIT), the ROCm port is
[ogaude/e-means-rocm](https://github.com/ogaude/e-means-rocm) (MIT).
