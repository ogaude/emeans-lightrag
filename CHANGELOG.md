# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); while in 0.x, a breaking change bumps
the minor version.

## [Unreleased]

## [0.1.0] - 2026-12-09

First release.

### Added

- `emeans-lightrag dedup`: finds near-duplicate entities in a LightRAG working directory
  by comparing embeddings of the entity names (or, with `--vectors stored`, the stored entity
  vectors), writes a reviewable plan (JSON and CSV), and with `--apply --from-report` merges the
  reviewed groups through LightRAG's `amerge_entities`, resumable through a JSONL log. Rows are
  blocked with e-means (`k = n / 10`, 3 epochs, each row compared in its own cluster and its 2
  nearest others) and every candidate pair is checked exactly in float32; entities of different
  types are not merged unless `--cross-type`; groups larger than `--max-group-size` are flagged
  for review and not applied.
- `emeans-lightrag recall`: blocking recall against an exhaustive search, to choose the cluster
  size and neighbor count.
- Python API: `plan_dedup`, `plan_from_vectors`, `apply_plan`, `DedupConfig`, `blocked_pairs`,
  `blocking_recall` and the plan types.
- `EmeansDiversityReranker` for LightRAG's `rerank_model_func`: clusters the retrieved chunks and
  keeps the most relevant chunk per cluster.
- Clustering, neighbor-cluster lookup, pair search and grouping through
  [emeans-core](https://pypi.org/project/emeans-core/) 0.2.5 or later, on the CPU (faiss) or,
  with the `gpu` extra and a GPU build of PyTorch, on AMD ROCm or NVIDIA GPUs.
- Recorded benchmarks behind every number in the README, with their scripts, in
  [benchmarks/](https://github.com/ogaude/emeans-lightrag/tree/main/benchmarks).

[Unreleased]: https://github.com/ogaude/emeans-lightrag/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ogaude/emeans-lightrag/releases/tag/v0.1.0
