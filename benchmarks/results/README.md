# Recorded benchmark results

Every run behind a number in the top-level README and the upstream design note
is kept here. Not recorded as a run: the GGUF file size (read from disk) and
the epoch counts of the first runs (`blocking_rx9060xt.json`, and 5 epochs for
`recall_mix_names.json` and `recall_mix_names_gemma.json`, the code default when
they were committed: cb66836 and a46c77c, before 651ef92; `blocking_rx9060xt.json` came with
93bd0be). Older runs stay for history; the README
cites the current ones.

| file | what | script |
|---|---|---|
| `blocking_rx9060xt.{json,log}` | blocking speed, first defaults (`k = n/50`, 5 epochs, threshold 0.92) | `bench_blocking.py` |
| `blocking_rx9060xt_v2.{json,log}` | blocking speed, current defaults (`k = n/10`, 3 epochs, threshold 0.95) | `bench_blocking.py` |
| `blocking_rx9060xt_v3_batched.{json,log}` | v3: batched exact verification (GPU + CPU) | `bench_blocking.py` |
| `blocking_rx9060xt_v4_fp16probe.{json,log}` | v4: float16 neighbor-cluster choice (GPU only) | `bench_blocking.py` |
| `profile_500k_v3.{json,log}`, `profile_500k_v4.{json,log}` | per-stage GPU time at 500k, before / after v4 | `profile_blocking.py` |
| `profile_500k_v5_{highest,high}.{json,log}` | same, at commit 3a3b61b, float32 precision `highest` / `high` (TF32 requested); `high` verifies near-threshold similarities on the CPU, padding cells included (fixed next) | `profile_blocking.py --precision` |
| `profile_500k_v6_{highest,high}.{json,log}` | same, at commit b9a59ac, after the padding fix | `profile_blocking.py --precision` |
| `profile_500k_v7_core.{json,log}` | same, on emeans-core 0.2.0 (neighbor-cluster choice and pair similarities) | `profile_blocking.py` |
| `profile_500k_v8_train_labels.{json,log}` | same, on emeans-core 0.2.4 with GPU labels from the last training pass (`fit(labels="train")`) | `profile_blocking.py` |
| `profile_500k_v9_single_normalize.{json,log}` | same (emeans-core 0.2.4), rows normalised once (`emeans_core.l2_normalize`), not again inside `cluster()` | `profile_blocking.py` |
| `profile_500k_v10_cluster_lists.{json,log}` | same (emeans-core 0.2.4), cluster lists built by a per-row dedup and a stable sort instead of `np.unique` over (cluster, row) keys (same lists) | `profile_blocking.py` |
| `probe_graph_500k_gpu.{json,log}` | neighbor-cluster choice at 500k: brute force over all centroids (float16, emeans-core) against a search limited to the home cluster's L nearest centroids (prototype, torch); time, agreement with float32, planted pairs missed | `probe_graph.py` |
| `probe_graph_real_names.{json,log}` | same comparison on the real entity names (bge-m3 and embeddinggemma-2, 7 633 rows, 3 seeds): true pairs found against exhaustive search, and the share of rows a triangle-inequality bound certifies | `probe_graph_real.py` (embeddings from the local `benchmarks/out/` caches) |
| `probe_graph_real_names_more_neighbors.{json,log}` | same, with 1 and 2 more neighbor clusters for brute fp16 and the graph search (widths 8, 16, 32) | `probe_graph_real.py --widths 8 16 32 --extra-neighbors 1 2` |
| `train_labels_{200k,500k}_gpu.{json,log}` | GPU `fit` time with float32 labels against training labels, 3 seeds each; planted pairs the blocked search misses with 0 and 2 neighbor clusters (emeans-core 0.2.4, emeans-rocm 0.2.16) | `compare_train_labels.py` |
| `connected_pairs_{200k,500k}_{gpu,cpu}.{json,log}` | the streamed search (`blocked_pairs(all_pairs=False)`) against `emeans_core.connected_pairs` 0.2.4 on the same clustering: time (median of 3) and agreement of groups, pair counts, per-row bounds, listed pairs and planted pairs; shuffled rows | `compare_connected_pairs.py` |
| `dense_pile_{cpu,gpu}.{json,log}` | same comparison on dense piles (3 000 to 9 000 near-identical rows, every pair similar): time and process peak memory, one process per run | `bench_dense_pile.py` |
| `normalize_cpu.{json,log}` | `_normalize` against `emeans_core.l2_normalize(zero_rows="keep")` 0.2.4, 1 to 500 000 rows of 768 (best of 5, or 200 below 10 000) | `compare_normalize.py` |
| `core_fit_500k_gpu.{json,log}`, `core_fit_50k_cpu.{json,log}` | `emeans_core.fit` against a direct e-means call (the GPU `direct` row: script at commit 4512d21) | `compare_core_fit.py` |
| `core_recall_real_names.log` | blocking recall on the real names (bge-m3, all rows, types ignored), before (`old/`) and after the move to emeans-core | inline script, not kept (output only) |
| `pile_memory_cpu.{json,log}` | peak memory of a plan with 0, 8 000 or 16 000 near-identical names among 40 000, streamed against all pairs kept (CPU) | `bench_pile_memory.py` |
| `profile_500k_v11_core025.{json,log}` | same as v10 on emeans-core 0.2.5 (certified neighbor lookup on ROCm), neighbors chosen as the nearest clusters other than the row's own | `profile_blocking.py` |
| `train_labels_500k_gpu_core025.{json,log}` | `train_labels_500k_gpu` again on emeans-core 0.2.5 with that neighbor rule | `compare_train_labels.py` |
| `connected_pairs_500k_gpu_core025.{json,log}` | `connected_pairs_500k_gpu` again on emeans-core 0.2.5: this package's former scan (commit fe81281) against `connected_pairs` | `compare_connected_pairs.py` (from fe81281) |
| `dense_pile_{cpu,gpu}_core025_{before,switched}.{json,log}` | dense piles on emeans-core 0.2.5: `before` runs this package's former scan (commit fe81281), `switched` the search through `connected_pairs`; both against `connected_pairs` called directly | `bench_dense_pile.py` |
| `pile_memory_cpu_core025.{json,log}` | `pile_memory_cpu` again with the search through `connected_pairs` (0.2.5) | `bench_pile_memory.py` |
| `merge_overlap_mix.{json,log}` | share of the bge-m3 merges (0.88 / 0.92 / 0.95) that embeddinggemma-2 (0.97 / 0.98 / 0.985) also proposes, as the same merge or in the same group; from the `_3ep` plans | `merge_overlap.py` |
| `recall_mix_names_core025.{json,log}`, `recall_mix_names_gemma_{0.90,0.97}_core025.{json,log}` | the real-graph recall sweeps again on emeans-core 0.2.5 (CPU, 3 epochs, all 7 633 rows; names from the caches in `benchmarks/out/`, no embedding calls) | `emeans-lightrag recall` |
| `plans/plan_mix_{names,gemma}_<t>_core025.json.gz`, `plans/plan_mix_0.88_core025.json.gz`, `plans_core025.log` | the real-graph plans again on emeans-core 0.2.5 (defaults, CPU): bge-m3 names, embeddinggemma-2 names, stored vectors at 0.88 | `emeans-lightrag dedup` |
| `merge_overlap_mix_core025.{json,log}` | `merge_overlap_mix` from the `_core025` plans | `merge_overlap.py --suffix core025` |
| `name_vs_stored_stats_core025.json` | `name_vs_stored_stats` from the 0.2.5 stored-vector plan at 0.88; its 2 `needs_review` groups list only each member's best pair, so it counts 610 listed pairs, not all 714, and is not used in the README | `name_vs_stored_stats.py` |
| `dry_run_timing_core025.{json,log}` | per-stage seconds of a dry run at the defaults (bge-m3 names, 0.95, CPU), 3 runs | `emeans-lightrag dedup` |
| `compare_versions_500k_gpu_core026.{json,log}` | `blocked_pairs` at 500k on emeans-core 0.2.6, the code before (commit a2dfb40) against after the move to `unit_rows` and `find_probes`: both searches, 4 alternating processes each, 5 runs per process | `compare_versions.py` |
| `connected_pairs_500k_gpu_core026_{before,unit_rows}.{json,log}` | `connected_pairs_500k_gpu` on emeans-core 0.2.6 with the code before (a2dfb40) and after that move; the `before` times of this package fall from 4.74 s to 3.39 s over the 5 runs, so `compare_versions_500k_gpu_core026` is the one cited | `compare_connected_pairs.py --repeat 5` |
| `profile_500k_v12_core026.{json,log}` | same as v11 on emeans-core 0.2.6; the neighbor stage is now `find_probes`, which also picks the clusters other than the row's own (not timed in v11) | `profile_blocking.py` |
| `dense_pile_{cpu,gpu}_core026.{json,log}` | `dense_pile` on emeans-core 0.2.6, search with `unit_rows` | `bench_dense_pile.py` |
| `pile_memory_cpu_core026.{json,log}` | `pile_memory_cpu` on emeans-core 0.2.6 | `bench_pile_memory.py` |
| `recall_mix_names_core026.{json,log}`, `recall_mix_names_gemma_{0.90,0.97}_core026.{json,log}` | the `_core025` recall sweeps on emeans-core 0.2.6: same recall and comparison counts; run while other jobs could use the CPU, so `cluster_seconds` is not a timing to cite | `emeans-lightrag recall` |
| `plans/plan_mix_*_core026.json.gz`, `plans_core026.log` | the `_core025` plans on emeans-core 0.2.6: same pairs, groups, merges and comparison counts; timings not to cite, as above | `emeans-lightrag dedup` |
| `recall_seeds_core025.{json,log}` | real-graph blocking recall (bge-m3 names, 0.90, defaults) over seeds 1-20, faiss `NumpyEmeans` called directly against `emeans_core.fit`; seed 1234 with both neighbor rules, both label kinds and both normalisations | `recall_seeds.py` |
| `tool_plan_cpu.{json,log}` | time and peak memory of a plan in the LightRAG port, before (`old`, every pair stored) and after (`new`) the streamed search, with and without a pile (CPU, 3 runs each, log shows the fastest) | `bench_tool_plan.py` |
| `probe_variants_500k.log` | neighbor-cluster choice: float32/float16/bfloat16, topk vs argmax, agreement with float32 | inline script, not kept (output only) |
| `epochs_rx9060xt.{json,log}` | e-means epochs vs k-means iterations, real names + synthetic 50k-500k | `bench_epochs.py` |
| `epochs_real_names_check.json` | first epochs run, real names only (sanity check) | `bench_epochs.py` |
| `recall_mix_names.json` | blocking recall sweep, real graph, bge-m3 names, 5 epochs (old default) | `emeans-lightrag recall` |
| `recall_mix_names_3ep.{json,log}` | same, current defaults (3 epochs), all 7 633 rows | `emeans-lightrag recall` |
| `recall_mix_names_gemma.json` | same with embeddinggemma-2 names, 5 epochs | `emeans-lightrag recall` |
| `recall_mix_names_gemma_{0.90,0.97}_3ep.{json,log}` | embeddinggemma-2 names, 3 epochs, thresholds 0.90 and 0.97 | `emeans-lightrag recall` |
| `name_vs_stored_stats.json` | share of stored-vector pairs with identical descriptions; random name-pair cosine per model | `name_vs_stored_stats.py` |
| `blocking_cpu_faiss_emeans.{json,log}` | CPU blocking with `faiss.contrib.e_means` (the library the upstream port uses) | `bench_blocking.py` |
| `merge_sample_mix.csv`, `merge_sample_mix_gemma.csv` | 100 labelled merges per model | `sample_merges.py` |
| `rerank_qa_mix.json` | reranker QA, 45 questions, answers and scores | `eval_rerank_qa.py` |
| `plans/plan_mix_*.json.gz`, `plans_3ep.log` | dedup plans on the real graph: stored vectors (`plan_mix_<t>`), bge-m3 names (`plan_mix_names_<t>`), embeddinggemma-2 names (`plan_mix_gemma_<t>`); 5 epochs, except `*_3ep` (current defaults; counts in `plans_3ep.log`) | `emeans-lightrag dedup` |
| `logs/llama_chat_mix.log.gz` | chat server log of the ingestion and QA (token counts, 4 096-token cap hits, per-slot speed) | `serve_local.sh chat` |
| `logs/ingest_mix_part{1,2}.log.gz` | LightRAG ingestion of the 20 documents (part 2 = after the restart with the output cap) | `ingest_ultradomain.py` |
| `logs/rerank_qa_mix.log.gz` | console log of the reranker QA run | `eval_rerank_qa.py` |

Hardware for all runs: AMD Radeon RX 9060 XT 16 GB (gfx1200), ROCm 10.1, torch 2.14,
faiss-cpu 1.16; emeans-rocm 0.2.11 unless a row says otherwise (the `train_labels_*` and
`*_core025*` runs used 0.2.16). Model setup for the model-dependent runs: see the
top-level README, "Model-dependent results".
