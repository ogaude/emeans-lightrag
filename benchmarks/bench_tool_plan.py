"""Time and peak memory of ``plan_from_vectors`` in standalone versions of the dedup tool (CPU).

Each ``--module label=path`` is one ``entity_dedup.py`` file, such as the LightRAG port
before and after a change. Every case runs in its own process, so the peak is its own.

    python benchmarks/bench_tool_plan.py --module old=a.py --module new=b.py --out results/x.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# backend, entities, near-identical names among them
CASES = [
    ("exhaustive", 10_000, 0),
    ("exhaustive", 50_000, 0),
    ("exhaustive", 30_000, 8_000),
    ("emeans", 10_000, 0),
    ("emeans", 50_000, 0),
    ("emeans", 40_000, 8_000),
]


def vectors(n: int, pile: int, d: int = 768) -> np.ndarray:
    """Topics, 2 % planted near-duplicates and an optional pile, in random row order."""
    rng = np.random.default_rng(0)

    def noise(m: int) -> np.ndarray:
        return rng.normal(size=(m, d)).astype(np.float32) / np.float32(np.sqrt(d))

    centres = rng.normal(size=(n // 40, d)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    x = centres[rng.integers(0, len(centres), n)] + noise(n)
    m = n // 50
    x[-m:] = x[:m] + 0.2 * noise(m)
    if pile:
        x[:pile] = x[0] + 0.05 * noise(pile)
    return x[rng.permutation(n)]


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_case(path: str, backend: str, n: int, pile: int, repeats: int) -> dict:
    spec = importlib.util.spec_from_file_location("tool", path)
    tool = importlib.util.module_from_spec(spec)
    sys.modules["tool"] = tool
    spec.loader.exec_module(tool)
    x = vectors(n, pile)
    records = [tool.EntityRecord(f"e{i}", "T", 1) for i in range(n)]
    before = peak_mb()
    seconds = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        plan = tool.plan_from_vectors(records, x, tool.DedupConfig(threshold=0.95, backend=backend))
        seconds.append(round(time.perf_counter() - t0, 3))
    return {
        "backend": backend,
        "n": n,
        "pile": pile,
        "seconds": seconds,
        "peak_mb": round(peak_mb()),
        "peak_mb_before_plan": round(before),
        "n_pairs": plan.n_pairs,
        "n_groups": len(plan.groups),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", action="append", help="label=path of an entity_dedup.py")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--case", nargs=4, help=argparse.SUPPRESS)  # path backend n pile, in a child process
    args = ap.parse_args()
    if args.case:
        path, backend, n, pile = args.case
        print(json.dumps(run_case(path, backend, int(n), int(pile), args.repeats)))
        return
    rows = []
    for backend, n, pile in CASES:
        for spec in args.module:
            label, path = spec.split("=", 1)
            cmd = [sys.executable, __file__, "--repeats", str(args.repeats), "--case", path, backend, str(n), str(pile)]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            row = {"module": label, **json.loads(out.splitlines()[-1])}
            rows.append(row)
            print(
                f"{label:>4} {backend:>10} n={n:>6} pile={pile:>5}: {min(row['seconds']):6.2f} s "
                f"(of {row['seconds']}), peak {row['peak_mb']} MB, {row['n_pairs']} pairs",
                flush=True,
            )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
