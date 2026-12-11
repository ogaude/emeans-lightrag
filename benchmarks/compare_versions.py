"""The blocked search (``blocked_pairs``) of two source trees of this package, same emeans-core.

Each run is a fresh process importing one tree (``PYTHONPATH``); the trees alternate (A B B A ...).
A run makes the same rows (shuffled, planted copies) and the same clustering (GPU, bf16, training
labels, ``k = n / 10``, 3 epochs), does one untimed search of each kind, then times ``--repeat``
searches of each kind and keeps the median: ``groups`` is ``all_pairs=False`` (what ``dedup`` uses),
``pairs`` is ``all_pairs=True`` (what ``recall`` uses). The clustering is not timed.

    git worktree add ../before a2dfb40
    python benchmarks/compare_versions.py ../before/src src --out out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def one(n: int, dim: int, repeat: int) -> dict:
    import emeans_core
    import numpy as np
    from bench_blocking import make_data

    import emeans_lightrag
    from emeans_lightrag._backend import cluster
    from emeans_lightrag.entity_dedup import DedupConfig, blocked_pairs

    x = make_data(n, dim)[np.random.default_rng(1).permutation(n)]
    config = DedupConfig(threshold=0.95)
    clustering = cluster(x, config.resolve_k(n), backend="gpu", seed=config.seed, nepochs=config.nepochs)
    out = {"tree": str(Path(emeans_lightrag.__file__).parent), "emeans_core": emeans_core.__version__}
    for name, all_pairs in (("groups", False), ("pairs", True)):
        blocked_pairs(x, None, config, clustering=clustering, all_pairs=all_pairs)
        times = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            found = blocked_pairs(x, None, config, clustering=clustering, all_pairs=all_pairs)
            times.append(time.perf_counter() - t0)
        digest = hashlib.sha256(repr((found.pairs, found.n_comparisons, found.n_pairs)).encode()).hexdigest()[:16]
        out[name] = {"median_s": float(np.median(times)), "runs_s": times, "pairs": found.n_pairs, "digest": digest}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trees", nargs="*", help="two src directories: before, after")
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.one:
        print(json.dumps(one(args.n, args.dim, args.repeat)))
        return
    trees = dict(zip(("before", "after"), args.trees, strict=True))
    rows = []
    for r in range(args.rounds):
        for label in trees if r % 2 == 0 else reversed(list(trees)):
            env = {**os.environ, "PYTHONPATH": str(Path(trees[label]).resolve())}
            cmd = [sys.executable, __file__, "--one", "--n", str(args.n), "--dim", str(args.dim)]
            cmd += ["--repeat", str(args.repeat)]
            res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, env=env)
            row = {"label": label, **json.loads(res.stdout.strip().splitlines()[-1])}
            if not Path(row.pop("tree")).is_relative_to(env["PYTHONPATH"]):
                raise SystemExit(f"{label}: the package was not imported from {trees[label]}")
            rows.append(row)
            shown = "  ".join(
                f"{m} {row[m]['median_s']:.2f} s ({', '.join(f'{t:.2f}' for t in row[m]['runs_s'])})"
                for m in ("groups", "pairs")
            )
            print(f"{label:6s}  {shown}", flush=True)
    for m in ("groups", "pairs"):
        med = {lb: sorted(r[m]["median_s"] for r in rows if r["label"] == lb) for lb in trees}
        same = len({r[m]["digest"] for r in rows}) == 1
        spans = "  ".join(f"{lb} {v[0]:.2f}-{v[-1]:.2f} s" for lb, v in med.items())
        print(f"{m}: medians of the {args.rounds} processes: {spans}; identical pairs and counts: {same}")
    if args.out:
        info = {"n": args.n, "dim": args.dim, "emeans_core": rows[0]["emeans_core"], "repeat": args.repeat}
        Path(args.out).write_text(json.dumps({"env": info, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
