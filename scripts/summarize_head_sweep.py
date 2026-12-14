"""
Summarize a value-head size sweep and pick one configuration on validation data.

Each sweep run (slurm/a100/04_head_sweep.sh) writes <sweep_dir>/<name>/metrics.json
(reward/train_value_head.py). The selection score is the within-anchor Spearman of
the pessimistic ensemble score on the VALIDATION anchors, averaged over the real and
the dreamed futures (the same quantity training uses to pick an epoch). Test metrics
are listed for reference only and never used to choose.

Among configurations within --tolerance of the best score, the one with the fewest
parameters wins: a smaller head is preferred unless a larger one is clearly better.

Usage:
    python scripts/summarize_head_sweep.py outputs/value_head/pusht_384_32/sweep \\
        --tolerance 0.01 --link outputs/value_head/pusht_384_32/selected
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def _score(metrics: dict, split: str) -> float:
    vals = [metrics.get(f"{split}_{mode}", {}).get("spearman_score") for mode in ("real", "dream")]
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else float("nan")


def load_runs(sweep_dir: Path) -> list[dict]:
    runs = []
    for mfile in sorted(sweep_dir.glob("*/metrics.json")):
        m = json.loads(mfile.read_text())
        runs.append({
            "name": mfile.parent.name,
            "dir": mfile.parent,
            "n_params": int(m.get("n_params", 0)),
            "shared_trunk": bool(m.get("shared_trunk", False)),
            "val": _score(m, "val"),
            "test": _score(m, "test"),
            "val_real": m.get("val_real", {}).get("spearman_score"),
            "val_dream": m.get("val_dream", {}).get("spearman_score"),
        })
    return runs


def select(runs: list[dict], tolerance: float) -> dict:
    scored = [r for r in runs if math.isfinite(r["val"])]
    if not scored:
        raise SystemExit("no run has a finite validation score")
    best = max(r["val"] for r in scored)
    near = [r for r in scored if r["val"] >= best - tolerance]
    return min(near, key=lambda r: (r["n_params"], -r["val"]))


def _f(x) -> str:
    return "n/a" if x is None or not math.isfinite(float(x)) else f"{float(x):.3f}"


def table(runs: list[dict], chosen: dict) -> str:
    lines = ["| run | params (all members) | val score | val real | val dream | test score |",
             "|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: r["n_params"]):
        mark = " (selected)" if r is chosen else ""
        lines.append(f"| {r['name']}{mark} | {r['n_params']:,} | {_f(r['val'])} | {_f(r['val_real'])} | "
                     f"{_f(r['val_dream'])} | {_f(r['test'])} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep_dir", type=Path)
    p.add_argument("--tolerance", type=float, default=0.01,
                   help="prefer the smallest run within this much of the best val score")
    p.add_argument("--link", type=Path, default=None, help="symlink pointing at the selected run")
    args = p.parse_args()

    runs = load_runs(args.sweep_dir)
    if not runs:
        raise SystemExit(f"no */metrics.json under {args.sweep_dir}")
    chosen = select(runs, args.tolerance)
    md = (f"# Value-head size sweep\n\nSelection: within-anchor Spearman of the pessimistic score on the "
          f"validation anchors (mean of real and dream), smallest run within {args.tolerance} of the best. "
          f"Test scores are for reference and were not used to choose.\n\n{table(runs, chosen)}\n\n"
          f"Selected: `{chosen['name']}`\n")
    (args.sweep_dir / "summary.md").write_text(md)
    (args.sweep_dir / "summary.json").write_text(json.dumps(
        {"selected": chosen["name"], "tolerance": args.tolerance,
         "runs": [{k: v for k, v in r.items() if k != "dir"} for r in runs]}, indent=2))
    print(md)
    if args.link is not None:
        if args.link.is_symlink() or args.link.exists():
            args.link.unlink()
        args.link.parent.mkdir(parents=True, exist_ok=True)
        args.link.symlink_to(os.path.relpath(chosen["dir"], args.link.parent))
        print(f"{args.link} -> {chosen['dir']}")


if __name__ == "__main__":
    main()
