"""
Analyze closed-loop evaluation results across conditions.

Takes results.json files produced by scripts/closed_loop_eval.py (conditions
share seeds, so success indicators are paired). Produces:
- success-rate bar chart with Wilson 95% CIs
- exact McNemar test on paired successes (headline), paired bootstrap on the
  success-rate difference, Wilcoxon signed-rank on per-seed max coverage
- latency / refinement-stats table
- LaTeX-ready summary table

Usage:
    python scripts/analyze_closed_loop.py \
        eval_output/closed_loop/baseline/results.json \
        eval_output/closed_loop/refine/results.json \
        eval_output/closed_loop/best_of_n/results.json \
        --output_dir eval_output/closed_loop/analysis
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats as sps


def load(path):
    with open(path) as f:
        r = json.load(f)
    eps = {e["seed"]: e for e in r["episodes"]}
    return r["aggregate"]["condition"], r, eps


def mcnemar_exact(succ_a: np.ndarray, succ_b: np.ndarray) -> dict:
    """Exact McNemar test (binomial on discordant pairs)."""
    b = int(np.sum(succ_b & ~succ_a))  # B succeeded where A failed
    c = int(np.sum(succ_a & ~succ_b))  # A succeeded where B failed
    n = b + c
    p = sps.binomtest(b, n, 0.5).pvalue if n > 0 else 1.0
    return {"b_only": b, "a_only": c, "discordant": n, "p_value": float(p)}


def paired_bootstrap(succ_a, succ_b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(succ_a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = succ_b[idx].mean() - succ_a[idx].mean()
    return {"diff_mean": float(diffs.mean()),
            "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="results.json paths")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for path in args.results:
        name, full, eps = load(path)
        runs[name] = {"full": full, "episodes": eps}

    shared_seeds = sorted(set.intersection(*[set(r["episodes"]) for r in runs.values()]))
    print(f"conditions: {list(runs)}  shared seeds: {len(shared_seeds)}")

    summary = {}
    for name, r in runs.items():
        agg = r["full"]["aggregate"]
        summary[name] = {
            "success_rate": agg["success_rate"],
            "ci95": agg["success_ci95"],
            "mean_max_coverage": agg["mean_max_coverage"],
            "trigger_fraction": agg.get("trigger_fraction"),
            "accept_fraction": agg.get("accept_fraction"),
            "mean_r_before": agg.get("mean_r_before"),
            "mean_r_after": agg.get("mean_r_after"),
            "refine_latency_mean_s": agg.get("refine_latency_mean_s"),
            "chunk_gen_s": agg.get("mean_chunk_gen_s"),
        }

    tests = {}
    for a, b in combinations(runs, 2):
        sa = np.array([runs[a]["episodes"][s]["success"] for s in shared_seeds])
        sb = np.array([runs[b]["episodes"][s]["success"] for s in shared_seeds])
        ca = np.array([runs[a]["episodes"][s]["max_coverage"] for s in shared_seeds])
        cb = np.array([runs[b]["episodes"][s]["max_coverage"] for s in shared_seeds])
        wil = sps.wilcoxon(cb, ca) if not np.allclose(ca, cb) else None
        tests[f"{b}_vs_{a}"] = {
            "mcnemar": mcnemar_exact(sa, sb),
            "bootstrap": paired_bootstrap(sa, sb),
            "wilcoxon_max_coverage_p": float(wil.pvalue) if wil else None,
            "success_a": float(sa.mean()), "success_b": float(sb.mean()),
        }

    report = {"summary": summary, "paired_tests": tests, "n_shared_seeds": len(shared_seeds)}
    with open(out / "analysis.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Bar chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    rates = [summary[n]["success_rate"] for n in names]
    errs = np.array([
        [summary[n]["success_rate"] - summary[n]["ci95"][0] for n in names],
        [summary[n]["ci95"][1] - summary[n]["success_rate"] for n in names],
    ])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(names, rates, yerr=errs, capsize=5,
           color=["tab:gray", "tab:red", "tab:blue"][: len(names)])
    for i, v in enumerate(rates):
        ax.text(i, v + 0.02, f"{v:.1%}", ha="center")
    ax.set_ylabel("success rate")
    ax.set_ylim(0, 1)
    ax.set_title(f"PushT closed-loop success (N={len(shared_seeds)}, Wilson 95% CI)")
    fig.savefig(out / "success_rates.png", dpi=150, bbox_inches="tight")

    # LaTeX table
    rows = []
    for n in names:
        s = summary[n]
        trig = f"{s['trigger_fraction']:.2f}" if s["trigger_fraction"] is not None else "--"
        lat = (f"{s['refine_latency_mean_s'] * 1000:.0f}"
               if s["refine_latency_mean_s"] else "--")
        rows.append(
            f"{n.replace('_', ' ')} & {s['success_rate']:.1%} "
            f"& [{s['ci95'][0]:.1%}, {s['ci95'][1]:.1%}] "
            f"& {s['mean_max_coverage']:.3f} & {trig} & {lat} \\\\"
        )
    table = "\n".join([
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Condition & Success & 95\% CI & Max coverage & Trigger frac. & Overhead (ms/chunk) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])
    (out / "summary_table.tex").write_text(table.replace("%", r"\%"))
    print(f"\nsaved: {out / 'analysis.json'}, success_rates.png, summary_table.tex")


if __name__ == "__main__":
    main()
