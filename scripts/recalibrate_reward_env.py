"""
Recompute goal/baseline embeddings + calibration for the reward estimator on
REAL PushT env frames.

Why: the original embeddings (embeddings/pusht/) anchor the goal at the mean
last frame of the synthetic dataset's episodes, which are not success states —
on env rollouts the estimated reward comes out anti-correlated with coverage
(Gate 2 in scripts/closed_loop_gates.py). Same estimator, env-native anchors:
- baseline embedding: mean VAE embedding of episode reset frames
- goal embedding:     mean VAE embedding of frames with coverage >= goal_threshold
- calibration:        est_min/est_max over collected raw rewards, then affine
  least-squares to coverage (so calibrated reward ~ predicted coverage and
  theta is interpretable in coverage units)

Frames come from baseline-policy rollouts (seeds disjoint from eval/pilot).
Held-out episodes report the honest Pearson r.

Every file is written atomically (temporary file + os.replace) and
calibration.json is written last, so its presence means the directory is
complete. calibration.json also stores provenance (checkpoint path, step,
weights, state-dict SHA-256, git commit) so the anchors can be tied to the
exact encoder weights they were computed with. Run it as its own job before
the evaluation jobs (see slurm/closed_loop_eval_768.sh).

Usage:
    python scripts/recalibrate_reward_env.py --episodes 50 --output_dir embeddings/pusht_env
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.provenance import provenance  # noqa: E402
from reward.latent_reward import LatentReward  # noqa: E402
from scripts.closed_loop_eval import load_policy, load_predictor, make_env  # noqa: E402
from scripts.closed_loop_gates import DEFAULT_CHECKPOINT, rollout_policy_frames  # noqa: E402
from scripts.refinement import FrameBuffer  # noqa: E402


def _atomic_write_bytes(path: Path, write_fn) -> None:
    """Write via a temporary file in the same directory, then os.replace."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_torch_save(obj, path: Path) -> None:
    _atomic_write_bytes(path, lambda tmp: torch.save(obj, tmp))


def atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, lambda tmp: Path(tmp).write_text(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--holdout", type=int, default=10)
    parser.add_argument("--seed_base", type=int, default=9300)
    parser.add_argument("--goal_threshold", type=float, default=0.9)
    parser.add_argument("--frame_skip", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--weights", choices=["auto", "ema", "raw"], default="auto",
                        help="world-model weights; must match the closed-loop run that uses "
                             "these anchors")
    parser.add_argument("--policy_id", type=str, default="lerobot/diffusion_pusht")
    parser.add_argument("--output_dir", type=str, default="embeddings/pusht_env_384_32")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    use_ema = {"auto": None, "ema": True, "raw": False}[args.weights]
    predictor = load_predictor(args.checkpoint, device, use_ema=use_ema)
    encoder = predictor._image_encoder
    policy, pre, post = load_policy(args.policy_id, device)
    env = make_env()

    # Pass 1 — collect per-frame VAE embeddings ([4]-dim spatial means) + coverage
    episodes = []
    for i in range(args.episodes):
        frames, coverages, _ = rollout_policy_frames(
            env, policy, pre, post, seed=args.seed_base + i
        )
        sel = list(range(0, len(coverages), args.frame_skip))
        batch = torch.stack(
            [FrameBuffer.preprocess(frames[k + 1]) for k in sel]
        ).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = encoder(batch)[0].mean(dim=1).cpu()  # [n_sel, C]
        reset_emb = encoder(
            FrameBuffer.preprocess(frames[0]).unsqueeze(0).unsqueeze(0).to(device)
        )[0, 0].mean(dim=0).cpu()
        episodes.append({
            "embeddings": emb,
            "coverage": np.array([coverages[k] for k in sel]),
            "reset_embedding": reset_emb,
        })
        print(f"episode {i + 1}/{args.episodes}: max_cov={max(coverages):.3f}", flush=True)

    fit_eps = episodes[: args.episodes - args.holdout]
    holdout_eps = episodes[args.episodes - args.holdout :]

    # Embedding anchors from the fit split only
    baseline_emb = torch.stack([e["reset_embedding"] for e in fit_eps]).mean(0)
    goal_frames = [
        e["embeddings"][e["coverage"] >= args.goal_threshold] for e in fit_eps
    ]
    goal_frames = torch.cat([g for g in goal_frames if len(g)], dim=0)
    print(f"goal frames (coverage >= {args.goal_threshold}): {len(goal_frames)}")
    if len(goal_frames) < 50:
        raise RuntimeError("Too few goal frames — lower --goal_threshold or add episodes")
    goal_emb = goal_frames.mean(0)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Raw rewards with the new anchors. LatentReward needs a calibration file to
    # load; an identity stub lives only in a private scratch directory, never in
    # the output directory that evaluation jobs read.
    with tempfile.TemporaryDirectory(prefix="recalib_") as scratch:
        scratch = Path(scratch)
        torch.save(goal_emb, scratch / "goal_embedding.pt")
        torch.save(baseline_emb, scratch / "baseline_embedding.pt")
        (scratch / "calibration.json").write_text(json.dumps(
            {"est_min": 0.0, "est_max": 1.0, "a": 1.0, "b": 0.0, "alpha": args.alpha}))
        reward = LatentReward(scratch, device)

    def raw_rewards(eps):
        r = [reward.raw(e["embeddings"].unsqueeze(1).to(device)).cpu().numpy() for e in eps]
        return r

    fit_raw = raw_rewards(fit_eps)
    all_raw = np.concatenate(fit_raw)
    all_cov = np.concatenate([e["coverage"] for e in fit_eps])
    est_min, est_max = float(all_raw.min()), float(all_raw.max())
    r_norm = (all_raw - est_min) / (est_max - est_min)
    a, b = np.polyfit(r_norm, all_cov, 1)

    # Honest evaluation on held-out episodes
    ho_raw = np.concatenate(raw_rewards(holdout_eps))
    ho_cov = np.concatenate([e["coverage"] for e in holdout_eps])
    ho_cal = a * (ho_raw - est_min) / (est_max - est_min) + b
    pearson = float(np.corrcoef(ho_cal, ho_cov)[0, 1])
    mae = float(np.abs(ho_cal - ho_cov).mean())
    fit_pearson = float(np.corrcoef(a * r_norm + b, all_cov)[0, 1])

    calib = {"est_min": est_min, "est_max": est_max,
             "gt_min": float(all_cov.min()), "gt_max": float(all_cov.max()),
             "a": float(a), "b": float(b), "alpha": args.alpha,
             "holdout_pearson": pearson, "holdout_mae": mae, "fit_pearson": fit_pearson}
    # Anchors first, calibration.json last: its presence marks a complete directory
    atomic_torch_save(goal_emb, out / "goal_embedding.pt")
    atomic_torch_save(baseline_emb, out / "baseline_embedding.pt")
    calib["provenance"] = provenance(model=predictor, args=args, embeddings_dir=out)
    atomic_write_text(out / "calibration.json", json.dumps(calib, indent=2))
    print("calibration:", json.dumps({k: v for k, v in calib.items() if k != "provenance"}, indent=2))
    print(f"fit split:     Pearson r = {fit_pearson:.3f} (n={len(all_cov)})")
    print(f"holdout split: Pearson r = {pearson:.3f}  MAE = {mae:.3f} (n={len(ho_cov)})")
    print(f"GATE {'PASSED' if pearson > 0.7 else 'FAILED'} (threshold 0.7)")


if __name__ == "__main__":
    main()
