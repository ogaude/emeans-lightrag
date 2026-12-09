"""emeans-lightrag's former ``_normalize`` (removed after this run, kept here) against
``emeans_core.l2_normalize(zero_rows="keep")`` (CPU).

Random float32 rows (one all-zero row included), several sizes: the dedup sizes and the reranker's
(one query, a few dozen documents). Best of ``--repeat`` runs after one warm-up; largest difference
between the two results, and whether zero rows stay zero.

    cd benchmarks; python compare_normalize.py --out results/normalize_cpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import emeans_core
import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    """emeans-lightrag's own normalisation until 2026-12-09 (``_backend._normalize``)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def best(fn, x, repeat: int) -> float:
    fn(x)
    out = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(x)
        out = min(out, time.perf_counter() - t0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 50, 10_000, 200_000, 500_000])
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out")
    args = ap.parse_args()

    def core(x):
        return emeans_core.l2_normalize(x, zero_rows="keep")

    rows = []
    for n in args.sizes:
        x = np.random.default_rng(0).normal(size=(n, args.dim)).astype(np.float32)
        x[n // 2] = 0
        repeat = args.repeat if n >= 10_000 else 200
        t_own, t_core = best(_normalize, x, repeat), best(core, x, repeat)
        a, b = _normalize(x), core(x)
        row = {
            "n": n,
            "lightrag_s": t_own,
            "core_s": t_core,
            "max_abs_diff": float(np.abs(a - b).max()),
            "zero_row_kept": bool(not b[n // 2].any()),
        }
        rows.append(row)
        print(
            f"n {n:7d}  lightrag {t_own * 1e3:9.3f} ms  core {t_core * 1e3:9.3f} ms  "
            f"max diff {row['max_abs_diff']:.1e}  zero row kept {row['zero_row_kept']}",
            flush=True,
        )
    if args.out:
        env = {"emeans_core": emeans_core.__version__, "numpy": np.__version__, "dim": args.dim}
        Path(args.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
