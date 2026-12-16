"""
Long-horizon ceiling of the branching harness: does the TRUE dense truth k env
steps after an anchor (PushT: coverage) rank that anchor's candidates by their
outcome G_out? No world model or reward model is involved, so each row is the
best a perfect world model dreaming k steps ahead, scored by the true dense
truth, could do.

Cross-fitted: the dense truth at t+k comes from one policy continuation m and
G_out is the mean over the other continuations. With the same continuation on
both sides, the correlation would go to 1 as k nears the episode end for a
trivial reason (it is the same rollout). The "half" column averages the dense
truth over one half of the continuations (several dreamed futures) and takes
G_out from the other half.

Also reports the reliability of the G_out labels themselves (split-half
within-anchor Spearman, Spearman-Brown corrected to all M continuations),
which bounds every ranking correlation measured against G_out.

Needs a harness generated with per-continuation outputs (G_out_runs,
dense_long) and M >= 2, e.g.
    CONTINUATIONS=10 HARNESS=eval_output/branching/pusht_v2_384_m10 bash slurm/a100/run_local.sh harness
    python scripts/long_horizon_ceiling.py --out_dir eval_output/branching/pusht_v2_384_m10
Writes <out_dir>/reports/long_horizon_ceiling.{json,md}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reward import metrics as M
from scripts.branching_validation import CORE_SOURCES, HarnessConfig, load_rows


def _rho(x, y) -> float:
    """Spearman over the rows where both are finite; NaN below 3 rows."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    return M.spearman(x[ok], y[ok]) if ok.sum() >= 3 else float("nan")


def _nanmean(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")


def _row_nanmean(x: np.ndarray) -> np.ndarray:
    """Mean over axis 1 ignoring NaN; NaN where a row has no finite value."""
    ok = np.isfinite(x)
    return np.where(ok.any(1), np.where(ok, x, 0.0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def anchor_stats(g_runs: np.ndarray, dense_long: np.ndarray, short: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-anchor statistics for one anchor.

    g_runs [n, M] G_out per continuation, dense_long [n, M, K], short: name ->
    [n] deterministic labels of the candidate's own window (G_short, ...).
    """
    m_runs = g_runs.shape[1]
    others = (g_runs.sum(1, keepdims=True) - g_runs) / (m_runs - 1)  # [n, M] G_out without run m
    a, b = np.arange(m_runs // 2), np.arange(m_runs // 2, m_runs)
    out = {
        "single": np.array([_nanmean([_rho(dense_long[:, m, k], others[:, m]) for m in range(m_runs)])
                            for k in range(dense_long.shape[2])]),
        "half": np.array([_nanmean([_rho(_row_nanmean(dense_long[:, s, k]), g_runs[:, o].mean(1))
                                    for s, o in ((a, b), (b, a))])
                          for k in range(dense_long.shape[2])]),
        "nan_frac": np.isnan(dense_long).mean(axis=(0, 1)),
        "split_half": _rho(g_runs[:, a].mean(1), g_runs[:, b].mean(1)),
    }
    for name, v in short.items():
        out[name] = _nanmean([_rho(v, others[:, m]) for m in range(m_runs)])
    return out


def ceiling(out_dir: str | Path, split: str = "all", n_boot: int = 2000) -> dict:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    offsets = list(meta["config"].get("long_offsets", HarnessConfig.long_offsets))
    rows = load_rows(out_dir)
    if "G_out_runs" not in rows.columns or "dense_long" not in rows.columns:
        raise SystemExit(f"{out_dir} has no per-continuation columns: regenerate it with this version of the harness")
    rows = rows[rows["source"].isin(CORE_SOURCES)]
    if split != "all":
        rows = rows[rows["split"] == split]
    short_cols = [c for c in ("G_short", "G_short_h12") if c in rows.columns]

    per = []
    for _aid, g in rows.groupby("anchor_id"):
        g_runs = np.stack([np.asarray(r, dtype=np.float64) for r in g["G_out_runs"]])
        if g_runs.ndim != 2 or g_runs.shape[1] < 2:
            raise SystemExit("need at least 2 continuations per candidate (CONTINUATIONS >= 2)")
        dense_long = np.stack([np.stack([np.asarray(x, dtype=np.float64) for x in r]) for r in g["dense_long"]])
        per.append(anchor_stats(g_runs, dense_long, {c: g[c].to_numpy(dtype=np.float64) for c in short_cols}))
    if not per:
        raise SystemExit(f"no anchors in split {split!r}")
    m_runs = len(rows["G_out_runs"].iloc[0])

    def boot(v):
        return M.bootstrap_mean(np.asarray(v, dtype=np.float64), n_boot=n_boot)

    sh = boot([p["split_half"] for p in per])
    r = sh["mean"]
    res = {
        "n_anchors": len(per), "continuations": m_runs, "split": split, "offsets": offsets,
        "label_reliability": {"split_half": sh, "spearman_brown_all_runs": 2 * r / (1 + r) if r > -1 else float("nan")},
        "short": {c: boot([p[c] for p in per]) for c in short_cols},
        "long": [{"offset": k,
                  "single": boot([p["single"][j] for p in per]),
                  "half": boot([p["half"][j] for p in per]),
                  "beyond_episode_frac": float(np.mean([p["nan_frac"][j] for p in per]))}
                 for j, k in enumerate(offsets)],
    }
    return res


def to_markdown(res: dict) -> str:
    def f(s):
        return f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}] (n={s['n']})"

    m = res["continuations"]
    rel = res["label_reliability"]
    lines = [
        "# Long-horizon ceiling",
        "",
        f"Split `{res['split']}`: {res['n_anchors']} anchors, core candidates, M = {m} continuations. "
        "Within-anchor Spearman with G_out, mean over anchors [95% bootstrap CI].",
        "",
        "| label | single run vs G_out of the others | half vs other half | past episode end |",
        "|---|---|---|---|",
    ]
    for c, s in res["short"].items():
        lines.append(f"| {c} (candidate's own window) | {f(s)} | -- | 0.00 |")
    for row in res["long"]:
        lines.append(f"| dense truth at t+{row['offset']} | {f(row['single'])} | {f(row['half'])} | "
                     f"{row['beyond_episode_frac']:.2f} |")
    lines += [
        "",
        "G_out label reliability (bounds every correlation above):",
        "",
        "| metric | value |",
        "|---|---|",
        f"| split-half Spearman ({m // 2} vs {m - m // 2} runs) | {f(rel['split_half'])} |",
        f"| Spearman-Brown, all {m} runs | {rel['spearman_brown_all_runs']:.3f} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True, help="branching harness directory")
    p.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    p.add_argument("--n_boot", type=int, default=2000)
    args = p.parse_args()
    res = ceiling(args.out_dir, args.split, args.n_boot)
    md = to_markdown(res)
    rep = Path(args.out_dir) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "long_horizon_ceiling.json").write_text(json.dumps(res, indent=2))
    (rep / "long_horizon_ceiling.md").write_text(md)
    print(md)
    print(f"saved: {rep / 'long_horizon_ceiling.md'}")


if __name__ == "__main__":
    main()
