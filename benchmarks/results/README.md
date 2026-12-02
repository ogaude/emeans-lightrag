# Recorded benchmark results

Every run behind a number in the top-level README is kept here.

| file | what | script |
|---|---|---|
| `blocking_rx9060xt.{json,log}` | blocking speed, first defaults (`k = n/50`, 5 epochs, threshold 0.92) | `bench_blocking.py` |
| `blocking_rx9060xt_v2.{json,log}` | blocking speed, current defaults (`k = n/10`, 3 epochs, threshold 0.95) | `bench_blocking.py` |
| `blocking_rx9060xt_v3_batched.{json,log}` | v3: batched exact verification (GPU + CPU) | `bench_blocking.py` |
| `blocking_rx9060xt_v4_fp16probe.{json,log}` | v4: float16 neighbor-cluster choice (GPU only) | `bench_blocking.py` |
| `profile_500k_v3.{json,log}`, `profile_500k_v4.{json,log}` | per-stage GPU time at 500k, before / after v4 | `profile_blocking.py` |
| `probe_variants_500k.log` | neighbor-cluster choice: float32/float16/bfloat16, topk vs argmax, agreement with float32 | inline script (see git log) |
| `epochs_rx9060xt.{json,log}` | e-means epochs vs k-means iterations, real names + synthetic 50k-500k | `bench_epochs.py` |
| `epochs_real_names_check.json` | first epochs run, real names only (sanity check) | `bench_epochs.py` |
| `recall_mix_names.json` | blocking recall sweep, real graph, bge-m3 names | `emeans-lightrag recall` |
| `recall_mix_names_gemma.json` | same with embeddinggemma-2 names | `emeans-lightrag recall` |
| `merge_sample_mix.csv`, `merge_sample_mix_gemma.csv` | 100 labelled merges per model | `sample_merges.py` |
| `rerank_qa_mix.json` | reranker QA, 45 questions, answers and scores | `eval_rerank_qa.py` |
| `plans/plan_mix_*.json.gz` | dedup plans on the real graph: stored vectors (`plan_mix_<t>`), bge-m3 names (`plan_mix_names_<t>`), embeddinggemma-2 names (`plan_mix_gemma_<t>`) | `emeans-lightrag dedup` |
| `logs/ingest_mix_part{1,2}.log.gz` | LightRAG ingestion of the 20 documents (part 2 = after the restart with the output cap) | `ingest_ultradomain.py` |
| `logs/rerank_qa_mix.log.gz` | console log of the reranker QA run | `eval_rerank_qa.py` |

Hardware for all runs: AMD Radeon RX 9060 XT 16 GB (gfx1200), ROCm 10.1, torch 2.14,
emeans-rocm 0.2.11, faiss-cpu 1.16. Model setup for the model-dependent runs: see the
top-level README, "Model-dependent results".
