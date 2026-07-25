"""
Evaluate reward estimation quality against ground-truth (next.reward) over N random episodes.

Computes episode-level metrics comparing the estimated regularized reward with the
ground-truth next.reward from the dataset, then plots the average across all N episodes.

Metrics computed per episode (then averaged):
  - MAE              – Mean Absolute Error
  - R²               – Coefficient of Determination
  - Pearson r        – Linear correlation
  - Spearman ρ       – Rank correlation

Usage:
    python reward/evaluate_reward.py \
        --n-samples 50 \
        --skip 5 \
        --alpha 0.5 \
        --embeddings reward_estimation_embeddings \
        --output-dir reward_estimation_embeddings/plots/
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from models import PredictorConfig
from models.encoder import VAEEncoder
from reward.goal_embedding import (
    compute_regularized_reward,
    encode_frame,
    get_episode_boundaries,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def _load_config(config_path: Path, config_dir: Path | None = None) -> OmegaConf:
    """Recursively resolve Hydra-style defaults and merge into a flat config."""
    if config_dir is None:
        config_dir = config_path.parent
    cfg = OmegaConf.load(config_path)
    defaults = OmegaConf.to_container(cfg.pop("defaults"), resolve=False) if "defaults" in cfg else []
    merged = OmegaConf.create({})
    for entry in defaults:
        if entry == "_self_":
            merged = OmegaConf.merge(merged, cfg)
        elif isinstance(entry, str):
            child = _load_config(config_dir / f"{entry}.yaml", config_dir)
            merged = OmegaConf.merge(merged, child)
        elif isinstance(entry, dict):
            for key, value in entry.items():
                child_path = config_dir / key / f"{value}.yaml"
                child = OmegaConf.load(child_path)
                merged = OmegaConf.merge(merged, OmegaConf.create({key: child}))
    if "_self_" not in defaults:
        merged = OmegaConf.merge(merged, cfg)
    return merged


def build_encoder(cfg, device: torch.device) -> VAEEncoder:
    model_cfg = PredictorConfig(
        image_channels=cfg.model.get("image_channels", 4),
        video_channels=cfg.model.get("video_channels", 1024),
        hidden_size=cfg.model.hidden_size,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        horizon=cfg.horizon,
        horizon_skip=cfg.horizon_skip,
        num_denoise_steps=cfg.model.num_denoise_steps,
        vae_repo=cfg.model.vae_repo,
        vjepa_repo=cfg.model.vjepa_repo,
        max_action_dim=cfg.model.get("max_action_dim", 32),
        max_state_dim=cfg.model.get("max_state_dim", 32),
        encoder_type=cfg.model.get("encoder_type", "vae"),
    )
    encoder = VAEEncoder(model_cfg).to(device)
    encoder.eval()
    return encoder


_R2_GT_STD_THRESHOLD = 0.01  # episodes with gt std below this get r2=nan (near-constant reward)


def compute_episode_metrics(
    predicted: list[float],
    ground_truth: list[float],
) -> dict[str, float]:
    """Compute all four metrics comparing predicted vs ground-truth reward lists.

    R² is set to nan when next.reward is near-constant (gt_std < _R2_GT_STD_THRESHOLD),
    since the metric is ill-defined and misleadingly negative in that case.
    """
    y_pred = np.array(predicted)
    y_true = np.array(ground_truth)

    mae = mean_absolute_error(y_true, y_pred)
    r2  = float("nan") if np.std(y_true) < _R2_GT_STD_THRESHOLD else r2_score(y_true, y_pred)

    if len(y_pred) < 2 or np.std(y_pred) == 0 or np.std(y_true) == 0:
        pearson  = float("nan")
        spearman = float("nan")
    else:
        pearson,  _ = pearsonr(y_true, y_pred)
        spearman, _ = spearmanr(y_true, y_pred)

    return {"mae": mae, "r2": r2, "pearson": pearson, "spearman": spearman}


def evaluate_episode(
    encoder: VAEEncoder,
    dataset,
    image_key: str,
    ep_start: int,
    ep_end: int,
    skip: int,
    goal_emb: torch.Tensor,
    baseline_emb: torch.Tensor,
    alpha: float,
    device: torch.device,
) -> tuple[list[float], list[float]] | None:
    """
    Collect raw (predicted, ground_truth) reward pairs for one episode.
    Returns None if fewer than 2 frames are available.
    """
    predicted, ground_truth = [], []

    for i in range(ep_start, ep_end + 1, skip):
        frame = dataset[i][image_key]
        state_emb = encode_frame(encoder, frame, device)
        est = compute_regularized_reward(state_emb, goal_emb, baseline_emb, alpha).item()
        gt = float(dataset.hf_dataset[i]["next.reward"])
        predicted.append(est)
        ground_truth.append(gt)

    if len(predicted) < 2:
        return None

    return predicted, ground_truth


def normalize_rewards(
    episode_pairs: list[tuple[list[float], list[float]]],
) -> tuple[list[tuple[list[float], list[float]]], float, float, float, float]:
    """
    Min-max normalize both estimated and ground-truth rewards to [0, 1] using
    global stats pooled across all episodes.
    Returns (normalized_pairs, est_min, est_max, gt_min, gt_max).
    """
    all_pred = [v for p, _ in episode_pairs for v in p]
    all_gt   = [v for _, g in episode_pairs for v in g]

    est_min, est_max = float(np.min(all_pred)), float(np.max(all_pred))
    gt_min,  gt_max  = float(np.min(all_gt)),   float(np.max(all_gt))

    est_denom = est_max - est_min if est_max > est_min else 1.0
    gt_denom  = gt_max  - gt_min  if gt_max  > gt_min  else 1.0

    normalized = [
        (
            [(v - est_min) / est_denom for v in p],
            [(v - gt_min)  / gt_denom  for v in g],
        )
        for p, g in episode_pairs
    ]
    return normalized, est_min, est_max, gt_min, gt_max


def fit_calibration(
    all_predicted: list[float],
    all_gt: list[float],
) -> tuple[float, float]:
    """
    Fit affine calibration r_gt ≈ a * r_est + b via OLS.
    Returns (a, b).
    """
    x = np.array(all_predicted).reshape(-1, 1)
    y = np.array(all_gt)
    reg = LinearRegression().fit(x, y)
    return float(reg.coef_[0]), float(reg.intercept_)


_COLOR       = "#4C72B0"   # main accent blue
_COLOR_DARK  = "#1f3d6e"   # darker shade for mean marker / annotation
_COLOR_REF   = "#c0392b"   # red for reference lines
_GRID_COLOR  = "#e0e0e0"

_METRIC_SPECS = [
    (
        "mae", "MAE", "Mean Absolute Error",
        "Lower is better  ·  0 = perfect",
        None,   # no reference line
        None,   # percentile clip (lo, hi) — None = auto
    ),
    (
        "r2", "R²", "Coefficient of Determination",
        "Higher is better  ·  1 = perfect,  0 = mean-baseline",
        0.0,    # reference: random baseline
        (5, 100),  # clip bottom 5 % — very negative R² are uninformative outliers
    ),
    (
        "pearson", "Pearson r", "Pearson Correlation",
        "Higher is better  ·  ±1 = perfect linear relationship",
        0.0,    # reference: no correlation
        None,
    ),
    (
        "spearman", "Spearman ρ", "Spearman Rank Correlation",
        "Higher is better  ·  ±1 = perfect rank agreement",
        0.0,    # reference: no correlation
        None,
    ),
]


def _plot_single_metric(
    values: np.ndarray,
    key: str,
    label: str,
    title: str,
    subtitle: str,
    ref_line: float | None,
    out_path: Path,
    n_samples: int,
    alpha: float,
    pct_clip: tuple[float, float] | None = None,
) -> None:
    """Render and save one polished metric figure."""
    mean_val   = float(np.mean(values))
    std_val    = float(np.std(values))
    median_val = float(np.median(values))

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8f9fa")

    # Subtle grid (behind everything)
    ax.yaxis.grid(True, color=_GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Violin
    parts = ax.violinplot(
        [values], positions=[0], widths=0.55,
        showmeans=False, showmedians=False, showextrema=False,
    )
    for pc in parts["bodies"]:
        pc.set_facecolor(_COLOR)
        pc.set_alpha(0.25)
        pc.set_edgecolor(_COLOR)
        pc.set_linewidth(1.2)

    # IQR bar
    q1, q3 = float(np.percentile(values, 25)), float(np.percentile(values, 75))
    ax.vlines(0, q1, q3, color=_COLOR, linewidth=5, alpha=0.45, zorder=3)

    # Median tick
    ax.scatter([0], [median_val], marker="_", s=300, color=_COLOR_DARK,
               linewidths=2.5, zorder=5)

    # Jittered episode points
    rng    = np.random.default_rng(0)
    jitter = rng.uniform(-0.13, 0.13, size=len(values))
    ax.scatter(
        jitter, values,
        alpha=0.55, s=22, color=_COLOR, zorder=4,
        edgecolors="white", linewidths=0.4,
    )

    # Mean diamond
    ax.scatter(
        [0], [mean_val],
        marker="D", s=90, color="white",
        edgecolors=_COLOR_DARK, linewidths=2, zorder=6,
    )

    # Reference line (e.g., R²=0, Pearson=0)
    if ref_line is not None:
        ax.axhline(
            ref_line, color=_COLOR_REF, linewidth=1.2,
            linestyle="--", alpha=0.7, zorder=2,
        )
        ax.text(
            0.97, ref_line,
            f"  ref = {ref_line:g}",
            va="bottom", ha="right", fontsize=8,
            color=_COLOR_REF, alpha=0.85,
            transform=ax.get_yaxis_transform(),
        )

    # Stats annotation box
    stats_text = (
        f"mean  {mean_val:+.4f}\n"
        f"± std  {std_val:.4f}\n"
        f"median {median_val:+.4f}"
    )
    ax.text(
        0.97, 0.03, stats_text,
        va="bottom", ha="right",
        fontsize=9, color=_COLOR_DARK,
        family="monospace",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=_GRID_COLOR, linewidth=1),
    )

    # Percentile-based y-axis clipping (reduces outlier visual dominance)
    if pct_clip is not None:
        lo_pct, hi_pct = pct_clip
        y_lo = float(np.percentile(values, lo_pct))
        y_hi = float(np.percentile(values, hi_pct))
        pad  = (y_hi - y_lo) * 0.08 or 0.05
        ax.set_ylim(y_lo - pad, y_hi + pad)

        # Count clipped outliers and mark each with a downward triangle on the bottom edge
        n_clipped = int(np.sum(values < y_lo - pad))
        if n_clipped > 0:
            clip_jitter = np.random.default_rng(1).uniform(-0.13, 0.13, size=n_clipped)
            ax.scatter(
                clip_jitter,
                np.full(n_clipped, y_lo - pad * 0.5),
                marker="v", s=30, color=_COLOR_REF, alpha=0.7,
                zorder=7, clip_on=False,
            )
            ax.text(
                0.03, 0.03,
                f"{n_clipped} outlier{'s' if n_clipped > 1 else ''} below axis",
                va="bottom", ha="left", fontsize=7.5, color=_COLOR_REF,
                transform=ax.transAxes,
            )

    # Axis labels & title
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1a1a2e")
    ax.text(
        0.5, 1.01, subtitle,
        ha="center", va="bottom", fontsize=8.5, color="#555555",
        transform=ax.transAxes,
    )
    ax.set_ylabel(label, fontsize=11, color="#333333")
    ax.set_xticks([])
    ax.set_xlim(-0.45, 0.45)

    # Remove top/right/bottom spines
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(_GRID_COLOR)

    # Footer
    fig.text(
        0.5, -0.01,
        f"n = {n_samples} random episodes  ·  α = {alpha}",
        ha="center", va="top", fontsize=8, color="#888888",
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"Saved → {out_path}")


def save_metric_plots(
    all_metrics: list[dict[str, float]],
    out_dir: Path,
    n_samples: int,
    alpha: float,
) -> None:
    """Save one PNG per metric into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, label, title, subtitle, ref_line, pct_clip in _METRIC_SPECS:
        values = np.array([m[key] for m in all_metrics if not np.isnan(m[key])])
        _plot_single_metric(
            values, key, label, title, subtitle, ref_line,
            out_dir / f"{key}.png",
            n_samples=n_samples,
            alpha=alpha,
            pct_clip=pct_clip,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n-samples", type=int, default=50,
                        help="Number of random episodes to evaluate (default: 50)")
    parser.add_argument("--skip", type=int, default=5,
                        help="Frame stride within each episode (default: 5)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Regularization weight α (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for episode sampling (default: 42)")
    parser.add_argument("--embeddings", type=Path,
                        default=Path("reward_estimation_embeddings"),
                        help="Directory containing goal_embedding.pt and baseline_embedding.pt")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/goal_embedding.yaml"),
                        help="Hydra config file (used to build encoder + load dataset)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory to write per-metric PNGs (default: <embeddings>/plots/)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Fit affine calibration (a·r_est + b = r_gt) and save coefficients")
    parser.add_argument("--sparse-threshold", type=float, default=0.05,
                        help="Skip episodes where the fraction of non-zero reward frames is "
                             "below this value (default: 0.05 = 5%%)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    cfg = _load_config(args.config)

    # Load embeddings
    goal_path      = args.embeddings / "goal_embedding.pt"
    baseline_path  = args.embeddings / "baseline_embedding.pt"
    if not goal_path.exists() or not baseline_path.exists():
        parser.error(
            f"Embeddings not found in {args.embeddings}. "
            "Run goal_embedding.py with mode=compute first."
        )
    goal_emb     = torch.load(goal_path,     map_location=device, weights_only=True)
    baseline_emb = torch.load(baseline_path, map_location=device, weights_only=True)
    log.info(f"Loaded embeddings (shape: {goal_emb.shape})")

    # Load dataset
    ds_cfg    = cfg.datasets[0]
    repo_id   = ds_cfg.repo_id
    image_key = ds_cfg.get("image_key", "observation.images.image")
    log.info(f"Loading dataset: {repo_id}")
    ds = LeRobotDataset(repo_id)

    if "next.reward" not in ds.hf_dataset.column_names:
        parser.error("Dataset does not contain 'next.reward'. Cannot compute metrics.")

    boundaries = get_episode_boundaries(ds)
    n_episodes = len(boundaries)
    log.info(f"Dataset has {n_episodes} episodes.")

    n_samples = min(args.n_samples, n_episodes)
    if n_samples < args.n_samples:
        log.warning(
            f"Requested {args.n_samples} samples but dataset only has {n_episodes} episodes. "
            f"Using all {n_episodes}."
        )

    random.seed(args.seed)
    sampled_indices = random.sample(range(n_episodes), n_samples)
    log.info(f"Sampled {n_samples} random episodes (seed={args.seed})")

    encoder = build_encoder(cfg, device)

    # Collect raw (predicted, gt) pairs per episode, keeping track of episode index
    episode_pairs: list[tuple[list[float], list[float]]] = []
    valid_ep_indices: list[int] = []
    n_sparse_skipped = 0
    for i, ep_idx in enumerate(sampled_indices):
        ep_start, ep_end = boundaries[ep_idx]

        # Skip sparse-reward episodes before running the encoder
        if args.sparse_threshold > 0:
            gt_frames = ds.hf_dataset[ep_start : ep_end + 1]["next.reward"]
            nonzero_frac = float(np.sum(np.array(gt_frames) > 0.01) / len(gt_frames))
            print(f"Episode {ep_idx}: non-zero reward fraction = {nonzero_frac:.3f}")
            if nonzero_frac < args.sparse_threshold:
                log.info(f"[{i + 1}/{n_samples}] Episode {ep_idx}: skipped (sparse reward, "
                         f"non-zero fraction={nonzero_frac:.3f} < {args.sparse_threshold})")
                n_sparse_skipped += 1
                continue

        log.info(f"[{i + 1}/{n_samples}] Episode {ep_idx}: frames {ep_start}–{ep_end}")
        result = evaluate_episode(
            encoder, ds, image_key,
            ep_start, ep_end, args.skip,
            goal_emb, baseline_emb, args.alpha, device,
        )
        if result is None:
            log.warning(f"  Episode {ep_idx} skipped (too short).")
            continue
        episode_pairs.append(result)
        valid_ep_indices.append(ep_idx)

    if n_sparse_skipped:
        log.info(f"Skipped {n_sparse_skipped} sparse-reward episodes "
                 f"(threshold={args.sparse_threshold})")

    if not episode_pairs:
        log.error("No valid episodes evaluated. Exiting.")
        sys.exit(1)

    # Raw metrics per episode
    raw_metrics = [compute_episode_metrics(p, g) for p, g in episode_pairs]

    def _log_summary(label: str, metrics: list[dict[str, float]], ep_indices: list[int]) -> None:
        log.info(f"── {label} ──")
        for key, name in [("mae", "MAE"), ("r2", "R²"), ("pearson", "Pearson"), ("spearman", "Spearman")]:
            vals = np.array([m[key] for m in metrics])
            finite = vals[np.isfinite(vals)]
            log.info(f"  {name}: mean={np.mean(finite):.4f}  std={np.std(finite):.4f}  "
                     f"min={np.min(finite):.4f}  max={np.max(finite):.4f}")

            # Outliers: more than 2 std below the mean
            threshold = np.mean(finite) - 2 * np.std(finite)
            outlier_mask = vals < threshold
            if outlier_mask.any():
                log.info(f"  {name} outliers (< mean − 2σ = {threshold:.4f}):")
                for idx, m, ep in zip(range(len(metrics)), metrics, ep_indices):
                    if outlier_mask[idx]:
                        gt_vals = episode_pairs[idx][1]
                        gt_std  = float(np.std(gt_vals))
                        log.info(
                            f"    ep {ep:4d}  {key}={m[key]:+.4f}  "
                            f"n_frames={len(gt_vals)}  gt_std={gt_std:.4f}"
                        )

    _log_summary("Raw", raw_metrics, valid_ep_indices)

    out_dir = args.output_dir or (args.embeddings / "plots")

    if args.calibrate:
        # Step 1 — min-max normalize both estimated and GT rewards to [0, 1]
        norm_pairs, est_min, est_max, gt_min, gt_max = normalize_rewards(episode_pairs)
        log.info(f"Normalization:    est=[{est_min:.6f}, {est_max:.6f}]  gt=[{gt_min:.6f}, {gt_max:.6f}]")

        norm_metrics = [compute_episode_metrics(p, g) for p, g in norm_pairs]
        _log_summary("Normalized", norm_metrics, valid_ep_indices)

        # Step 2 — fit affine calibration on top of normalized rewards
        all_pred_norm = [v for p, _ in norm_pairs for v in p]
        all_gt        = [v for _, g in norm_pairs for v in g]
        a, b = fit_calibration(all_pred_norm, all_gt)
        log.info(f"Calibration fit:  r_calibrated = {a:.6f} · r_norm + {b:.6f}")

        calib_path = args.embeddings / "calibration.json"
        calib_path.write_text(json.dumps(
            {"est_min": est_min, "est_max": est_max,
             "gt_min": gt_min,   "gt_max": gt_max,
             "a": a, "b": b, "alpha": args.alpha},
            indent=2,
        ))
        log.info(f"Saved calibration → {calib_path}")

        # Calibrated metrics per episode
        calib_pairs   = [([a * v + b for v in p], g) for p, g in norm_pairs]
        calib_metrics = [compute_episode_metrics(p, g) for p, g in calib_pairs]
        _log_summary("Normalized + Calibrated", calib_metrics, valid_ep_indices)

        save_metric_plots(raw_metrics,   out_dir / "raw",        len(raw_metrics),   args.alpha)
        save_metric_plots(norm_metrics,  out_dir / "normalized", len(norm_metrics),  args.alpha)
        save_metric_plots(calib_metrics, out_dir / "calibrated", len(calib_metrics), args.alpha)
    else:
        save_metric_plots(raw_metrics, out_dir, len(raw_metrics), args.alpha)


if __name__ == "__main__":
    main()
