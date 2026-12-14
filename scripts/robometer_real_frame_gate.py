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

T1 (within-anchor ranking on real branched futures from a Brancher):
  - Spearman and Kendall tau-b between the judge score and G_out (and G_short
    when present), per anchor, then mean with a bootstrap CI over anchors;
  - top-1 regret G(best) - G(argmax judge), against the default chunk's and
    the expected random-candidate regret; fraction of anchors where the
    judge's choice beats the default in truth.
  Pass (plan 4.3): mean Spearman with G_out above 0 with the CI excluding 0
  (the options doc suggests about 0.2), and top-1 better than random.

Brancher (structural; reconcile with envs/branching.py when it lands):

    brancher.anchors() -> iterable of anchors with
        .anchor_id, .task (str), .prefix_frames (uint8 [P, H, W, 3]: episode
        first frame + real history, newest last), optional .default_index (0)
    brancher.candidates(anchor) -> list of action chunks (index 0 = policy default)
    brancher.branch(anchor, chunk) -> result with
        .frames (uint8 [k, H, W, 3]: real frames at the dream offsets, frame 0 = t),
        .g_out (float), optional .g_short (float)

Build one with `--brancher module:factory` (called with --brancher-kwargs as
keyword arguments). Metric functions are local; move them to reward/metrics.py
when the branching track adds it.

Examples (GPU, after the lerobot >= 0.7.1 upgrade):

    python scripts/robometer_real_frame_gate.py t0 \
        --success-repo lerobot/libero_10_image --failure-repo n3puiol/libero_failures_lerobot \
        --n-episodes 100 --out outputs/robometer_gate/t0
    python scripts/robometer_real_frame_gate.py t1 --brancher envs.branching:make_libero_brancher \
        --brancher-kwargs '{"suite": "libero_10", "anchors_per_task": 10}' \
        --image-flip none --out outputs/robometer_gate/t1
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reward.pixel_judge import DEFAULT_CHECKPOINT, FLIPS, RobometerJudge, even_indices  # noqa: E402
from scripts.label_with_teacher import KNOWN_IMAGE_KEYS  # noqa: E402

# ---------------------------------------------------------------------------
# Metrics (local; reconcile with reward/metrics.py)
# ---------------------------------------------------------------------------


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties count one half)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(stats.spearmanr(a, b).statistic)


def kendall(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(stats.kendalltau(a, b).statistic)  # tau-b


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi) over the finite values, percentile bootstrap."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def top1(scores: Sequence[float], truth: Sequence[float], default: int = 0) -> dict[str, float]:
    """Regret of the judge's pick, of the default and of a random pick."""
    s, g = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    pick = int(np.argmax(s))
    best = g.max()
    return {
        "regret": float(best - g[pick]),
        "regret_default": float(best - g[default]),
        "regret_random": float(best - g.mean()),
        "beats_default": float(g[pick] > g[default]),
        "pick": pick,
    }


def summarize(rows: list[dict], keys: Sequence[str]) -> dict[str, dict[str, float]]:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        mean, lo, hi = bootstrap_ci(vals)
        out[k] = {"mean": mean, "ci_lo": lo, "ci_hi": hi,
                  "n": int(sum(np.isfinite(v) for v in vals))}
    return out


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
        **summarize(succ_rows, ["voc", "wrong_task_drop", "static_rise", "real_rise"]),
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


@runtime_checkable
class Brancher(Protocol):
    def anchors(self) -> Iterable[Any]: ...

    def candidates(self, anchor: Any) -> list[Any]: ...

    def branch(self, anchor: Any, chunk: Any) -> Any: ...


def collect_anchor(brancher: Brancher, anchor) -> dict:
    """Execute every candidate from the anchor; real frames and ground truth."""
    chunks = brancher.candidates(anchor)
    results = [brancher.branch(anchor, c) for c in chunks]
    frames = torch.stack([torch.as_tensor(np.asarray(r.frames)) for r in results])
    g_short = [getattr(r, "g_short", None) for r in results]
    return {
        "anchor_id": getattr(anchor, "anchor_id", None),
        "task": anchor.task,
        "prefix": torch.as_tensor(np.asarray(anchor.prefix_frames)),
        "frames": frames,  # [N, k, H, W, 3]
        "g_out": np.asarray([float(r.g_out) for r in results]),
        "g_short": None if any(g is None for g in g_short) else np.asarray(g_short, dtype=np.float64),
        "default": int(getattr(anchor, "default_index", 0)),
    }


def score_anchor(judge: RobometerJudge, a: dict, frame_indices: Sequence[int] | None = None) -> dict:
    t0 = time.perf_counter()
    scores = judge.score_sequences(a["frames"], a["task"], a["prefix"], frame_indices).numpy()
    row = {"anchor_id": a["anchor_id"], "n": len(scores), "seconds": time.perf_counter() - t0,
           "spearman_g_out": spearman(scores, a["g_out"]),
           "kendall_g_out": kendall(scores, a["g_out"]),
           **{f"{k}_g_out": v for k, v in top1(scores, a["g_out"], a["default"]).items()},
           "scores": scores.tolist(), "g_out": a["g_out"].tolist()}
    if a["g_short"] is not None:
        row["spearman_g_short"] = spearman(scores, a["g_short"])
        row["kendall_g_short"] = kendall(scores, a["g_short"])
        row["ceiling_g_short_g_out"] = spearman(a["g_short"], a["g_out"])
    return row


def run_t1(judge: RobometerJudge, anchors: list[dict], frame_indices: Sequence[int] | None = None
           ) -> tuple[dict, list[dict]]:
    rows = [score_anchor(judge, a, frame_indices) for a in anchors]
    keys = ["spearman_g_out", "kendall_g_out", "regret_g_out", "regret_default_g_out",
            "regret_random_g_out", "beats_default_g_out", "spearman_g_short", "kendall_g_short",
            "ceiling_g_short_g_out", "seconds"]
    summary = summarize(rows, keys)
    sp = summary["spearman_g_out"]
    reg = [r["regret_g_out"] - r["regret_random_g_out"] for r in rows]
    summary["regret_minus_random"] = dict(zip(("mean", "ci_lo", "ci_hi"), bootstrap_ci(reg), strict=True))
    summary["pass_spearman"] = bool(np.isfinite(sp["ci_lo"]) and sp["ci_lo"] > 0)
    summary["pass_top1"] = bool(summary["regret_minus_random"]["ci_hi"] < 0)
    return summary, rows


def make_brancher(spec: str, kwargs: dict) -> Brancher:
    mod, _, fn = spec.partition(":")
    factory: Callable[..., Brancher] = getattr(importlib.import_module(mod), fn)
    b = factory(**kwargs)
    if not isinstance(b, Brancher):
        raise TypeError(f"{spec} returned {type(b).__name__}, which lacks anchors/candidates/branch")
    return b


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
    t1.add_argument("--brancher", required=True, help="module:factory returning a Brancher")
    t1.add_argument("--brancher-kwargs", default="{}", help="JSON keyword arguments for the factory")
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
        brancher = make_brancher(args.brancher, json.loads(args.brancher_kwargs))
        anchors = [collect_anchor(brancher, a) for a in brancher.anchors()]
        for flip in _flips(args.image_flip):
            summary, rows = run_t1(judge_for(flip, args.mode, args.max_batch), anchors, args.frame_indices)
            _write(out, f"t1_flip_{flip}", summary, rows, {**config, "image_flip": flip})


if __name__ == "__main__":
    main()
