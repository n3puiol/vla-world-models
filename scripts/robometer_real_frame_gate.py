"""
Gates T0 and T1 for the Robometer judge on REAL LIBERO frames (Phase 4.3).

Protocol: review/REWARD_MODEL_OPTIONS.md section 6; decision rule:
review/REWARD_IMPL_PLAN.md 4.3. No world model is involved: the judge sees
real frames through the same input assembly it uses for dreams
(reward.pixel_judge.RobometerJudge.score_sequences).

T0 (episode level, LeRobot datasets of successes and failures):
  - success AUROC of the final-frame success probability and progress
    (successes vs failures), each episode subsampled to 8 frames;
  - VOC: Spearman of progress with time on successful episodes;
  - wrong instruction: final progress with the true task minus with another
    task of the same set (must be clearly > 0);
  - static video: the first frame repeated; progress at the end minus at the
    start (must not rise);
  - each of the above with image_flip "none" and "180", to pick the orientation.

T1 (within-anchor ranking on real branched futures). Reads the dataset that
the branching harness writes with
`python scripts/branching_validation.py generate --out_dir D` (Brancher in
envs/branching.py; layout in review/BRANCHING_HARNESS.md on that branch):
    D/candidates.parquet (or D/rows/anchor_*.parquet): one row per candidate
        (anchor_id, candidate_id, source, G_out, G_short, task, split,
        latent_file, latent_index, ...); the policy default has
        source == "policy_default"
    D/latents/anchor_<id>.npz: first_frame [H, W, 3], history_frames
        [k, H, W, 3] (oldest first, ending at t), real_frames [Nc, h, H, W, 3]
        (real futures at the dream offsets, offset 0 = t), all uint8
  The judge prefix is first_frame plus `--n-history` frames spread over
  history_frames (the newest kept); each candidate's future is
  real_frames[latent_index]. Metrics, per anchor, then mean with a bootstrap
  CI over anchors:
  - Spearman and Kendall tau-b between the judge score and G_out (and G_short);
  - top-1 regret G(best) - G(argmax judge), against the default chunk's and
    the expected random-candidate regret; how often the judge's choice beats
    the default in truth.
  Pass (plan 4.3): mean Spearman with G_out above 0 with the CI excluding 0
  (the options doc suggests about 0.2), and top-1 better than random.

Metrics come from reward/metrics.py (branching track) when it is importable,
otherwise from the local copies below, which follow the same definitions.

Examples (GPU, after the lerobot >= 0.7.1 upgrade):

    python scripts/robometer_real_frame_gate.py t0 \
        --success-repo lerobot/libero_10_image --failure-repo n3puiol/libero_failures_lerobot \
        --n-episodes 100 --out outputs/robometer_gate/t0
    python scripts/robometer_real_frame_gate.py t1 --branching-dir outputs/branching/libero10 \
        --image-flip none --out outputs/robometer_gate/t1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reward.pixel_judge import DEFAULT_CHECKPOINT, FLIPS, RobometerJudge, even_indices  # noqa: E402
from scripts.label_with_teacher import KNOWN_IMAGE_KEYS  # noqa: E402

# ---------------------------------------------------------------------------
# Metrics: reward/metrics.py when present, else local copies with the same
# definitions (NaN on constant input, tie-aware top-1, percentile bootstrap)
# ---------------------------------------------------------------------------


def _degenerate(x: np.ndarray, y: np.ndarray) -> bool:
    return len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0


def _spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return math.nan if _degenerate(x, y) else float(stats.spearmanr(x, y).statistic)


def _kendall(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return math.nan if _degenerate(x, y) else float(stats.kendalltau(x, y).statistic)


def _auroc(scores, labels) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _top1(scores, truth, default_index: int = 0) -> dict[str, float]:
    """Score ties at the max are a uniform random pick among the tied set, so
    every value is the expectation over that pick; beats_default averages the
    per-candidate win (1) / tie (0.5) / loss (0) credits over the tied set."""
    s, g = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    best = g.max()
    chosen = g[np.flatnonzero(s == s.max())]
    d = g[default_index]
    credit = np.where(chosen > d, 1.0, np.where(chosen == d, 0.5, 0.0))
    return {"regret": float(best - chosen.mean()), "regret_default": float(best - d),
            "regret_random": float(best - g.mean()),
            "beats_default": float(credit.mean()),
            "gain_vs_default": float(chosen.mean() - d)}


def _bootstrap_mean(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": math.nan, "lo": math.nan, "hi": math.nan, "n": 0}
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    lo, hi = np.quantile(v[idx].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": len(v)}


try:
    from reward.metrics import auroc, bootstrap_mean, kendall, spearman, top1
except ImportError:
    auroc, bootstrap_mean, kendall, spearman, top1 = _auroc, _bootstrap_mean, _kendall, _spearman, _top1


# ---------------------------------------------------------------------------
# T0: episode level
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Episode:
    frames: torch.Tensor  # uint8 [T, H, W, 3], already subsampled to <= max_frames
    task: str
    success: bool
    source: str = ""
    episode_index: int = -1


def run_t0(judge: RobometerJudge, episodes: list[Episode], seed: int = 0) -> tuple[dict, list[dict]]:
    """T0 metrics for one judge configuration (one orientation)."""
    rng = np.random.default_rng(seed)
    tasks = sorted({e.task for e in episodes})
    rows = []
    for e in episodes:
        frames = e.frames.unsqueeze(0)
        prog, succ = judge.score_trajectories(frames, e.task)
        row = {"source": e.source, "episode_index": e.episode_index, "task": e.task,
               "success": int(e.success), "progress_last": float(prog[0, -1]),
               "success_prob_last": float(succ[0, -1]),
               "voc": spearman(np.arange(prog.shape[1]), prog[0].numpy())}
        if e.success:
            others = [t for t in tasks if t != e.task]
            if others:
                wrong = others[int(rng.integers(len(others)))]
                wprog, _ = judge.score_trajectories(frames, wrong)
                row["wrong_task_drop"] = row["progress_last"] - float(wprog[0, -1])
            static = e.frames[:1].expand(e.frames.shape[0], -1, -1, -1).unsqueeze(0)
            sprog, _ = judge.score_trajectories(static, e.task)
            row["static_rise"] = float(sprog[0, -1] - sprog[0, 0])
            row["real_rise"] = float(prog[0, -1] - prog[0, 0])
        rows.append(row)
    labels = [r["success"] for r in rows]
    succ_rows = [r for r in rows if r["success"]]
    summary = {
        "n_success": int(sum(labels)),
        "n_failure": int(len(labels) - sum(labels)),
        "auroc_success_prob": auroc([r["success_prob_last"] for r in rows], labels),
        "auroc_progress": auroc([r["progress_last"] for r in rows], labels),
        **{k: bootstrap_mean([r[k] for r in succ_rows if k in r])
           for k in ("voc", "wrong_task_drop", "static_rise", "real_rise")},
        "frac_wrong_task_drop_pos": float(np.mean([r["wrong_task_drop"] > 0 for r in succ_rows
                                                   if "wrong_task_drop" in r] or [math.nan])),
        "frac_static_rise_gt_0.05": float(np.mean([r["static_rise"] > 0.05 for r in succ_rows] or [math.nan])),
    }
    summary["pass_auroc"] = bool(summary["auroc_success_prob"] > 0.75 or summary["auroc_progress"] > 0.75)
    return summary, rows


def load_episodes(repo_id: str, success: bool, n: int, max_frames: int, image_key: str | None,
                  root: str | None = None, revision: str | None = None) -> list[Episode]:
    """n episodes spread over a LeRobot dataset, each read at max_frames evenly
    spaced frames (first and last kept). lerobot >= 0.6 dataset API."""
    from lerobot.datasets import LeRobotDataset

    key = image_key or KNOWN_IMAGE_KEYS.get(repo_id)
    if key is None:
        raise SystemExit(f"no known camera key for {repo_id}; pass --image-key")
    ds = LeRobotDataset(repo_id, root=root, revision=revision, download_videos=True)
    total = ds.meta.total_episodes
    out = []
    for ep in even_indices(total, min(n, total)):
        meta = ds.meta.episodes[ep]
        start, end = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        mapping = ds.absolute_to_relative_idx
        pos = [start + i for i in even_indices(end - start, max_frames)]
        pos = [p if mapping is None else mapping[p] for p in pos]
        items = [ds[p] for p in pos]
        img = torch.stack([it[key] for it in items])  # [T, C, H, W] float in [0, 1]
        frames = (img.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).to(torch.uint8)
        out.append(Episode(frames, str(items[0]["task"]), success, repo_id, ep))
    return out


# ---------------------------------------------------------------------------
# T1: within-anchor ranking on real branched futures
# ---------------------------------------------------------------------------

CORE_SOURCES = ("policy_default", "policy", "perturb", "hold", "reverse")


def read_candidates(branching_dir: Path) -> pd.DataFrame:
    """The harness's candidate table (candidates.parquet, or the per-anchor
    rows/anchor_*.parquet of an unfinished run)."""
    path = branching_dir / "candidates.parquet"
    if path.exists():
        return pd.read_parquet(path)
    parts = sorted((branching_dir / "rows").glob("anchor_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no candidates.parquet or rows/anchor_*.parquet in {branching_dir}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def _npz_path(branching_dir: Path, latent_file: str) -> Path:
    p = Path(latent_file)
    if p.is_absolute():
        return p
    return branching_dir / p if (branching_dir / p).exists() else branching_dir / "latents" / p.name


def judge_prefix(first_frame: np.ndarray, history_frames: np.ndarray, n_history: int) -> np.ndarray:
    """[1 + n, H, W, 3]: the episode's first frame, then n frames spread over the
    real history (oldest first, the newest, frame t, always kept)."""
    k = len(history_frames)
    idx = [k - 1] if n_history == 1 else even_indices(k, n_history)
    return np.concatenate([first_frame[None], history_frames[idx]], axis=0)


def load_branching_anchors(
    branching_dir: str | Path,
    split: str | None = "test",
    sources: Sequence[str] | None = CORE_SOURCES,
    n_history: int = 2,
) -> list[dict]:
    """Anchors for run_t1 from the branching harness's generated dataset."""
    d = Path(branching_dir)
    df = read_candidates(d)
    if split is not None and "split" in df:
        df = df[df["split"] == split]
    if sources is not None and "source" in df:
        df = df[df["source"].isin(list(sources))]
    anchors = []
    for anchor_id, g in df.sort_values(["anchor_id", "candidate_id"]).groupby("anchor_id", sort=True):
        files = g["latent_file"].unique()
        if len(files) != 1:
            raise ValueError(f"anchor {anchor_id}: candidates spread over {len(files)} latent files")
        with np.load(_npz_path(d, str(files[0])), allow_pickle=False) as z:
            prefix = judge_prefix(z["first_frame"], z["history_frames"], n_history)
            frames = z["real_frames"][g["latent_index"].to_numpy()]
        default = np.flatnonzero(g["source"].to_numpy() == "policy_default") if "source" in g else []
        g_short = g["G_short"].to_numpy(dtype=np.float64) if "G_short" in g else None
        if g_short is not None and not np.isfinite(g_short).any():
            g_short = None
        anchors.append({
            "anchor_id": int(anchor_id),
            "task": str(g["task"].iloc[0]) if "task" in g else "",
            "prefix": torch.from_numpy(np.ascontiguousarray(prefix)),
            "frames": torch.from_numpy(np.ascontiguousarray(frames)),  # [N, h, H, W, 3]
            "g_out": g["G_out"].to_numpy(dtype=np.float64),
            "g_short": g_short,
            "default": int(default[0]) if len(default) else 0,
            "candidate_ids": g["candidate_id"].tolist(),
            "sources": g["source"].tolist() if "source" in g else None,
        })
    return anchors


def score_anchor(judge: RobometerJudge, a: dict, frame_indices: Sequence[int] | None = None) -> dict:
    t0 = time.perf_counter()
    scores = judge.score_sequences(a["frames"], a["task"], a["prefix"], frame_indices).numpy()
    row = {"anchor_id": a["anchor_id"], "n": len(scores), "seconds": time.perf_counter() - t0,
           "spearman_g_out": spearman(scores, a["g_out"]),
           "kendall_g_out": kendall(scores, a["g_out"]),
           **{f"{k}_g_out": v for k, v in top1(scores, a["g_out"], a["default"]).items()},
           "candidate_ids": a.get("candidate_ids"), "scores": scores.tolist(), "g_out": a["g_out"].tolist()}
    if a["g_short"] is not None:
        row["spearman_g_short"] = spearman(scores, a["g_short"])
        row["kendall_g_short"] = kendall(scores, a["g_short"])
        row["ceiling_g_short_g_out"] = spearman(a["g_short"], a["g_out"])
    return row


def run_t1(judge: RobometerJudge, anchors: list[dict], frame_indices: Sequence[int] | None = None
           ) -> tuple[dict, list[dict]]:
    rows = [score_anchor(judge, a, frame_indices) for a in anchors]
    keys = ["spearman_g_out", "kendall_g_out", "regret_g_out", "regret_default_g_out",
            "regret_random_g_out", "beats_default_g_out", "gain_vs_default_g_out", "spearman_g_short",
            "kendall_g_short", "ceiling_g_short_g_out", "seconds"]
    summary = {k: bootstrap_mean([r[k] for r in rows if k in r]) for k in keys}
    summary["regret_minus_random"] = bootstrap_mean(
        [r["regret_g_out"] - r["regret_random_g_out"] for r in rows])
    sp = summary["spearman_g_out"]
    summary["n_anchors"] = len(rows)
    summary["pass_spearman"] = bool(np.isfinite(sp["lo"]) and sp["lo"] > 0)
    summary["pass_top1"] = bool(summary["regret_minus_random"]["hi"] < 0)
    return summary, rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _flips(arg: str) -> list[str]:
    return list(FLIPS) if arg == "both" else [arg]


def _write(out: Path, name: str, summary: dict, rows: list[dict], config: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_summary.json").write_text(json.dumps({"config": config, **summary}, indent=2))
    with open(out / f"{name}_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[gate] {name}: {json.dumps(summary, indent=1)}")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="gate", required=True)

    def common(p, flip_default):
        p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
        p.add_argument("--checkpoint-revision", default=None)
        p.add_argument("--device", default="cuda")
        p.add_argument("--image-flip", choices=("none", "180", "both"), default=flip_default)
        p.add_argument("--max-frames", type=int, default=8)
        p.add_argument("--frame-size", type=int, default=224, help="square size every frame is resized to")
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=0)

    t0 = sub.add_parser("t0", help="episode-level sanity gate")
    common(t0, "both")
    t0.add_argument("--success-repo", default="lerobot/libero_10_image")
    t0.add_argument("--failure-repo", default="n3puiol/libero_failures_lerobot")
    t0.add_argument("--success-image-key", default=None)
    t0.add_argument("--failure-image-key", default=None)
    t0.add_argument("--n-episodes", type=int, default=100, help="per dataset")

    t1 = sub.add_parser("t1", help="within-anchor ranking on real branched futures")
    common(t1, "none")
    t1.add_argument("--branching-dir", required=True,
                    help="output dir of `scripts/branching_validation.py generate`")
    t1.add_argument("--split", default="test", help="anchor split to report on ('all' for every split)")
    t1.add_argument("--all-sources", action="store_true",
                    help="also score non-core candidates (e.g. policy_sweep)")
    t1.add_argument("--n-history", type=int, default=2, help="real history frames after the first frame")
    t1.add_argument("--mode", default="progress_delta",
                    choices=("progress_delta", "progress_last", "success_prob"))
    t1.add_argument("--frame-indices", type=int, nargs="*", default=None,
                    help="future frames to score up to (default: all)")
    t1.add_argument("--max-batch", type=int, default=None)

    args = ap.parse_args(argv)
    out = Path(args.out)
    size = (args.frame_size, args.frame_size)
    backend = None  # loaded once, shared by both orientations

    def judge_for(flip: str, mode: str = "progress_delta", max_batch=None) -> RobometerJudge:
        nonlocal backend
        j = RobometerJudge(args.checkpoint, revision=args.checkpoint_revision, device=args.device,
                           mode=mode, image_flip=flip, max_frames=args.max_frames, frame_size=size,
                           backend=backend, max_batch=max_batch)
        backend = j.backend
        return j

    config = dict(vars(args))
    if args.gate == "t0":
        eps = (load_episodes(args.success_repo, True, args.n_episodes, args.max_frames, args.success_image_key)
               + load_episodes(args.failure_repo, False, args.n_episodes, args.max_frames,
                               args.failure_image_key))
        for flip in _flips(args.image_flip):
            summary, rows = run_t0(judge_for(flip), eps, args.seed)
            _write(out, f"t0_flip_{flip}", summary, rows, {**config, "image_flip": flip})
    else:
        anchors = load_branching_anchors(args.branching_dir, None if args.split == "all" else args.split,
                                         None if args.all_sources else CORE_SOURCES, args.n_history)
        if not anchors:
            raise SystemExit(f"no anchors in {args.branching_dir} for split {args.split!r}")
        if not all(a["task"] for a in anchors):
            raise SystemExit("anchors without a task instruction (PushT?); the judge needs LIBERO tasks")
        for flip in _flips(args.image_flip):
            summary, rows = run_t1(judge_for(flip, args.mode, args.max_batch), anchors, args.frame_indices)
            _write(out, f"t1_flip_{flip}", summary, rows, {**config, "image_flip": flip})


if __name__ == "__main__":
    main()
