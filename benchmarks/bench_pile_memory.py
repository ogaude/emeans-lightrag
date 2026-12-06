"""Peak memory and time of a plan when many entity names are near-identical (a "pile"), on the CPU.

``stream`` is what ``plan_from_vectors`` does; ``all-pairs`` keeps every pair and
groups them afterwards, as the plan did before. Each run is its own process;
memory is the process's peak resident size (Linux), interpreter, libraries and
input vectors included.

    python benchmarks/bench_pile_memory.py --out benchmarks/results/pile_memory_cpu.json
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from emeans_lightrag.entity_dedup import DedupConfig, EntityRecord, blocked_pairs, build_groups, plan_from_vectors


def one(n: int, pile: int, dim: int, mode: str) -> dict:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    if pile:
        x[:pile] = x[0] + 0.01 * rng.normal(size=(pile, dim)).astype(np.float32)
    records = [EntityRecord(f"e{i}", "T", 1) for i in range(n)]
    config = DedupConfig(backend="cpu")
    t0 = time.perf_counter()
    if mode == "stream":
        plan = plan_from_vectors(records, x, config)
        n_pairs, groups = plan.n_pairs, plan.groups
    else:
        search = blocked_pairs(x, [r.entity_type for r in records], config)
        n_pairs, groups = search.n_pairs, build_groups(records, search.pairs, config.max_group_size)
    return {
        "n": n,
        "pile": pile,
        "dim": dim,
        "mode": mode,
        "seconds": time.perf_counter() - t0,
        "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "n_pairs": n_pairs,
        "groups": len(groups),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--piles", default="0,8000,16000")
    ap.add_argument("--out")
    ap.add_argument("--one", nargs=2, metavar=("PILE", "MODE"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(one(args.n, int(args.one[0]), args.dim, args.one[1])))
        return
    rows = []
    for pile in args.piles.split(","):
        for mode in ("stream", "all-pairs"):
            cmd = [sys.executable, __file__, "--n", str(args.n), "--dim", str(args.dim), "--one", pile, mode]
            row = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()[-1])
            rows.append(row)
            print(
                f"n {row['n']}  pile {row['pile']:>6}  {mode:9s} {row['seconds']:6.1f} s  peak {row['peak_mb']:6.0f} MB"
                f"  pairs {row['n_pairs']:>9,}  groups {row['groups']}",
                flush=True,
            )
    if args.out:
        Path(args.out).write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
