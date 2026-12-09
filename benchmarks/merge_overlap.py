"""Share of one model's proposed merges that another model's plan also proposes.

A merge is a (source, target) pair of a group the plan applies (``needs_review`` groups
are not applied). "Same merge" means the other plan merges the same source into the
same target; "same group" means the two names end up in one applied group of the other
plan, whichever is the target. Reads the recorded plans in ``results/plans/`` (``--suffix``).

    python benchmarks/merge_overlap.py --out benchmarks/results/merge_overlap_mix.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

PLANS = Path(__file__).parent / "results" / "plans"
PAIRS = [("0.88", "0.97"), ("0.92", "0.98"), ("0.95", "0.985")]


def merges(path: Path) -> tuple[set[tuple[str, str]], dict[str, str], int]:
    with gzip.open(path) as f:
        plan = json.load(f)
    pairs: set[tuple[str, str]] = set()
    group_of: dict[str, str] = {}
    for g in plan["groups"]:
        if g["needs_review"]:
            continue
        for s in g["sources"]:
            pairs.add((s, g["target"]))
        for name in [g["target"], *g["sources"]]:
            group_of[name] = g["group_id"]
    return pairs, group_of, plan["n_merges"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--suffix", default="3ep", help="plan file suffix: 3ep (2026-12-02) or core025")
    args = ap.parse_args()
    rows = []
    for bge, gemma in PAIRS:
        a, _, n_a = merges(PLANS / f"plan_mix_names_{bge}_{args.suffix}.json.gz")
        b, b_group, _ = merges(PLANS / f"plan_mix_gemma_{gemma}_{args.suffix}.json.gz")
        same_merge = len(a & b)
        same_group = sum(1 for s, t in a if s in b_group and b_group.get(s) == b_group.get(t))
        row = {
            "bge_m3_threshold": float(bge),
            "embeddinggemma_threshold": float(gemma),
            "bge_m3_merges": len(a),
            "bge_m3_n_merges_field": n_a,
            "same_merge": same_merge,
            "same_group": same_group,
        }
        rows.append(row)
        print(
            f"bge-m3 {bge} ({len(a)} merges) vs embeddinggemma {gemma}: "
            f"same merge {same_merge} ({same_merge / len(a):.1%}), "
            f"same group {same_group} ({same_group / len(a):.1%})"
        )
    if args.out:
        out = {"plans": f"results/plans/*_{args.suffix}.json.gz", "rows": rows}
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
