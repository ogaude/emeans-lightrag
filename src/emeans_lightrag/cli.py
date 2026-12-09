"""``emeans-lightrag`` command line.

    emeans-lightrag dedup  --working-dir ./rag_storage --threshold 0.95            # dry run
    emeans-lightrag dedup  --working-dir ./rag_storage --apply --from-report plan.json
    emeans-lightrag recall --working-dir ./rag_storage --cluster-sizes 25,50,100 --neighbor-clusters 0,1,2

Storage backends follow LightRAG's own environment variables
(``LIGHTRAG_KV_STORAGE``, ``LIGHTRAG_VECTOR_STORAGE``, ``LIGHTRAG_GRAPH_STORAGE``,
``LIGHTRAG_DOC_STATUS_STORAGE``, plus each backend's connection variables), and
``.env`` in the current directory is loaded first, as the LightRAG server does.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ._backend import BACKENDS, cluster, resolve_backend
from .entity_dedup import (
    DedupConfig,
    DedupPlan,
    apply_plan,
    blocking_recall,
    collect_entities,
    embed_names,
    plan_dedup,
)


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is a lightrag-hku dependency; be tolerant anyway
        return
    load_dotenv(dotenv_path=".env", override=False)


def _detect_embedding_dim(working_dir: str, workspace: str) -> int | None:
    """Embedding dim recorded by a file-backed entity vector store, if there is one."""
    base = Path(working_dir) / workspace if workspace else Path(working_dir)
    path = base / "vdb_entities.json"
    if path.exists():
        try:
            with open(path, encoding="utf-8") as fh:
                head = fh.read(4096)
            # NanoVectorDB writes "embedding_dim" first; avoid parsing a huge file.
            key = '"embedding_dim":'
            if key in head:
                return int(head.split(key, 1)[1].split(",", 1)[0].strip())
            return int(json.loads(path.read_text(encoding="utf-8"))["embedding_dim"])
        except (ValueError, KeyError, OSError):
            return None
    return None


def _import_attr(spec: str) -> Any:
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit(f"an embedding function must look like 'package.module:attribute', got {spec!r}")
    obj = getattr(importlib.import_module(module_name), attr)
    return obj() if callable(obj) and not hasattr(obj, "embedding_dim") else obj


def _name_embedder(args: argparse.Namespace):
    """The function that embeds entity names, when it differs from the rag's own."""
    return _import_attr(args.name_embedding_func) if args.name_embedding_func else None


def _env_embedding_func():
    """The embedding function the LightRAG server would build from .env (lightrag-hku >= 1.5)."""
    try:
        from lightrag.api.config import global_args
        from lightrag.api.lightrag_server import create_embedding_function_from_args
    except ImportError as exc:
        raise SystemExit(
            "This run needs the real embedding function: --apply re-embeds each merged entity, and "
            "--vectors names (the default) embeds every entity name. "
            "Either install the server extra (pip install 'lightrag-hku[api]>=1.5') and configure "
            "EMBEDDING_* in .env, or pass --embedding-func package.module:factory. "
            "For a dry run without embedding calls use --vectors stored. "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    return create_embedding_function_from_args(global_args)


def _build_rag(args: argparse.Namespace, *, need_embedding: bool):
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc

    async def _no_llm(*_a, **_k) -> str:
        raise RuntimeError("emeans-lightrag never calls the LLM")

    if args.embedding_func:
        embedding_func = _import_attr(args.embedding_func)
    elif need_embedding:
        embedding_func = _env_embedding_func()
    else:
        dim = args.embedding_dim or (int(os.environ["EMBEDDING_DIM"]) if os.environ.get("EMBEDDING_DIM") else None)
        dim = dim or _detect_embedding_dim(args.working_dir, args.workspace)
        if dim is None:
            raise SystemExit("cannot tell the embedding dimension: pass --embedding-dim or set EMBEDDING_DIM")

        async def _no_embed(texts: list[str], **_k) -> np.ndarray:
            raise RuntimeError("a dry run never embeds")

        embedding_func = EmbeddingFunc(embedding_dim=dim, max_token_size=8192, func=_no_embed)

    kwargs: dict[str, Any] = {
        "working_dir": args.working_dir,
        "workspace": args.workspace,
        "llm_model_func": _no_llm,
        "embedding_func": embedding_func,
    }
    for field_name, env in (
        ("kv_storage", "LIGHTRAG_KV_STORAGE"),
        ("vector_storage", "LIGHTRAG_VECTOR_STORAGE"),
        ("graph_storage", "LIGHTRAG_GRAPH_STORAGE"),
        ("doc_status_storage", "LIGHTRAG_DOC_STATUS_STORAGE"),
    ):
        if os.environ.get(env):
            kwargs[field_name] = os.environ[env]
    return LightRAG(**kwargs)


def _config_from_args(args: argparse.Namespace, **overrides: Any) -> DedupConfig:
    values = dict(
        threshold=args.threshold,
        cluster_size=args.cluster_size,
        k=args.k,
        neighbor_clusters=args.neighbor_clusters,
        cross_type=args.cross_type,
        max_group_size=getattr(args, "max_group_size", 10),
        backend=args.backend,
        vectors=args.vectors,
        seed=args.seed,
        nepochs=args.epochs,
    )
    values.update(overrides)
    return DedupConfig(**values)


def _print_plan(plan: DedupPlan, limit: int) -> None:
    print(f"entities: {plan.n_entities} (+{plan.n_without_vector} without a stored vector)")
    print(f"clusters: k={plan.k}, backend={plan.cluster_backend} {plan.cluster_detail or ''}")
    print(f"comparisons: {plan.n_comparisons:,} (exhaustive would be {plan.n_entities * (plan.n_entities - 1) // 2:,})")
    review = sum(g.needs_review for g in plan.groups)
    print(
        f"pairs >= {plan.config.threshold}: {plan.n_pairs}; groups: {len(plan.groups)} "
        f"({review} need review); merges: {plan.n_merges}"
    )
    print("timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in plan.timings.items()))
    for g in plan.groups[:limit]:
        flag = "  [needs review]" if g.needs_review else ""
        print(
            f"  {g.target!r} <- {g.sources}  [{g.entity_type}, sim {g.min_similarity:.3f}-{g.max_similarity:.3f}]{flag}"
        )
    if len(plan.groups) > limit:
        print(f"  ... {len(plan.groups) - limit} more groups in the report")


async def _dedup(args: argparse.Namespace) -> int:
    if args.apply and not args.from_report:
        print(
            "note: --apply without --from-report recomputes the plan; review a dry-run report first "
            "and pass it with --from-report to apply exactly what you reviewed.",
            file=sys.stderr,
        )
    needs_names = args.vectors == "names" and not args.from_report and not args.name_embedding_func
    rag = _build_rag(args, need_embedding=args.apply or needs_names)
    await rag.initialize_storages()
    try:
        if args.from_report:
            plan = DedupPlan.read_json(args.from_report)
        else:
            plan = await plan_dedup(
                rag, _config_from_args(args), name_cache=args.name_cache, name_embedding_func=_name_embedder(args)
            )
        _print_plan(plan, args.show)
        if args.out:
            plan.write_json(args.out)
            print(f"report: {args.out}")
        if args.csv:
            plan.write_csv(args.csv)
            print(f"csv: {args.csv}")
        if not args.apply:
            print("dry run: nothing was changed (add --apply to merge)")
            return 0
        counts = await apply_plan(
            rag, plan, args.log, include_needs_review=args.include_needs_review, stop_on_error=args.stop_on_error
        )
        print(f"apply: {counts} (log: {args.log})")
        return 1 if counts["failed"] else 0
    finally:
        await rag.finalize_storages()


async def _recall(args: argparse.Namespace) -> int:
    rag = _build_rag(args, need_embedding=args.vectors == "names" and not args.name_embedding_func)
    await rag.initialize_storages()
    try:
        records, vectors, missing = await collect_entities(rag, fetch_vectors=args.vectors == "stored")
        if args.vectors == "names":
            embedder = _name_embedder(args) or rag.embedding_func
            vectors = await embed_names(embedder, [r.name for r in records], cache_path=args.name_cache)
    finally:
        await rag.finalize_storages()
    types = [r.entity_type for r in records]
    sizes = [int(s) for s in args.cluster_sizes.split(",")]
    neighbors = [int(s) for s in args.neighbor_clusters.split(",")]
    rows = []
    print(
        f"entities: {len(records)}, threshold {args.threshold}, sample {args.sample}, "
        f"backend {resolve_backend(args.backend)}"
    )
    print(
        f"{'cluster_size':>12} {'k':>6} {'nbrs':>4} {'recall':>7} {'true':>6} "
        f"{'comparisons':>12} {'frac':>7} {'cluster_s':>9}"
    )
    for size in sizes:
        base = DedupConfig(threshold=args.threshold, cluster_size=size, backend=args.backend, seed=args.seed)
        # One clustering per k, shared by every neighbor setting.
        clustering = cluster(
            vectors, base.resolve_k(len(records)), backend=args.backend, seed=args.seed, nepochs=args.epochs
        )
        for nb in neighbors:
            cfg = DedupConfig(
                threshold=args.threshold,
                cluster_size=size,
                neighbor_clusters=nb,
                cross_type=args.cross_type,
                backend=args.backend,
                seed=args.seed,
            )
            r = blocking_recall(vectors, types, cfg, sample_size=args.sample, seed=args.seed, clustering=clustering)
            rows.append({"cluster_size": size, **r.__dict__})
            print(
                f"{size:>12} {r.k:>6} {nb:>4} {r.recall:>7.3f} {r.true_pairs:>6} {r.comparisons:>12,} "
                f"{r.comparison_fraction:>7.3f} {r.cluster_seconds:>9.3f}"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"report: {args.out}")
    return 0


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--working-dir", default=os.environ.get("WORKING_DIR", "./rag_storage"))
    p.add_argument("--workspace", default=os.environ.get("WORKSPACE", ""))
    p.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="cosine similarity at which two entities count as duplicates (default 0.95, for bge-m3 names)",
    )
    p.add_argument("--cross-type", action="store_true", help="allow merges across entity types")
    p.add_argument("--backend", choices=BACKENDS, default="auto", help="clustering backend (default auto)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--epochs", type=int, default=3, help="e-means epochs (default 3; 2-3 match k-means run to convergence)"
    )
    p.add_argument("--embedding-dim", type=int, help="embedding dim for a dry run (default: EMBEDDING_DIM or detected)")
    p.add_argument("--embedding-func", help="'package.module:attr' giving a LightRAG EmbeddingFunc (or a factory)")
    p.add_argument(
        "--vectors",
        choices=("names", "stored"),
        default="names",
        help="compare embeddings of the entity names (default; embeds each name once) or the stored "
        "name+description vectors (no embedding calls, but entities sharing a description look alike)",
    )
    p.add_argument("--name-cache", help=".npz file caching name embeddings between runs (one file per model)")
    p.add_argument(
        "--name-embedding-func",
        help="'package.module:attr' embedding the names with another model than the rag's (any dimension); "
        "the rag's own function is then only needed to apply a plan (dedup --apply)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="emeans-lightrag", description=__doc__.split("\n\n")[0].replace("``", ""))
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("dedup", help="find (and optionally merge) near-duplicate entities")
    _common(d)
    d.add_argument("--cluster-size", type=int, default=10, help="average entities per cluster: k = n / size")
    d.add_argument("--k", type=int, help="number of clusters (overrides --cluster-size)")
    d.add_argument("--neighbor-clusters", type=int, default=2, help="also search the N nearest other clusters")
    d.add_argument("--max-group-size", type=int, default=10, help="larger groups are flagged and not applied")
    d.add_argument("--out", help="write the full plan as JSON")
    d.add_argument("--csv", help="write one row per merge as CSV")
    d.add_argument("--show", type=int, default=20, help="groups to print")
    d.add_argument("--apply", action="store_true", help="merge with amerge_entities (default: dry run)")
    d.add_argument("--from-report", help="apply the groups of a saved JSON plan instead of recomputing")
    d.add_argument("--log", default="emeans_dedup_log.jsonl", help="resumable JSONL log of applied groups")
    d.add_argument("--include-needs-review", action="store_true", help="also apply groups above --max-group-size")
    d.add_argument("--stop-on-error", action="store_true")

    r = sub.add_parser("recall", help="measure blocking recall vs exhaustive search for several k")
    _common(r)
    r.add_argument("--cluster-sizes", default="10,25,50,100,200")
    r.add_argument("--neighbor-clusters", default="0,1,2")
    r.add_argument("--sample", type=int, default=2000, help="rows whose exhaustive pairs are the ground truth")
    r.add_argument("--out", help="write the results as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    handler = {"dedup": _dedup, "recall": _recall}[args.command]
    return asyncio.run(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
