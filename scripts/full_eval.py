"""
Full evaluation suite for the HALlucinator predictor.

Covers:
  1. Multi-sample evaluation (held-out split) with N stochastic rollouts per sample
     → per-timestep mean ± std for: PSNR, SSIM, LPIPS, latent MSE, latent cosine sim
  2. Best-of-N oracle metric (upper bound on stochastic quality)
  3. FVD (Fréchet Video Distance) over the full eval set using a R3D-18 backbone
  4. Goal-embedding reward: predicted frames vs GT frames, using the same
     CLIP-style reward from reward/goal_embedding.py
  5. Ablations:
       a) Conditioned on actions vs null (no-action) token
       b) Varying number of denoising steps (speed vs quality)
       c) Metric degradation over the prediction horizon (t+1 … t+T)

Outputs (all in --output_dir):
  results.json               — all aggregated numbers
  frames_sample_N.png        — frame comparison for first K samples
  metrics_vs_horizon.png     — per-timestep mean ± std curves
  ablation_actions.png       — w/ vs w/o action conditioning
  ablation_denoise.png       — quality vs denoising steps
  goal_reward.png            — predicted vs GT reward curves

Requirements (beyond the project deps):
  pip install lpips scikit-image

FVD note: uses torchvision R3D-18 features as a proxy for I3D. Numerically
different from the canonical FVD but ranks models consistently.

Usage:
  python scripts/full_eval.py \\
      --checkpoint /path/to/checkpoint.pt \\
      --repo_id HuggingFaceVLA/libero \\
      --image_key observation.images.image \\
      --num_eval_samples 100 \\
      --num_rollouts 5 \\
      --output_dir full_eval_output
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.loader import create_lerobot_dataset, eval_dataset_kwargs
from data.utils import LeRobotDataConfig, Observation
from models import Predictor
from models.checkpoint import load_predictor
from models.provenance import provenance  # noqa: E402
from reward.goal_embedding import (
    compute_regularized_reward,
    encode_frame,
    get_episode_boundaries,
)
from models.encoder import VAEEncoder

# Optional dependencies — degrade gracefully
try:
    import lpips as lpips_lib
    _LPIPS_AVAILABLE = True
except ImportError:
    warnings.warn("lpips not installed — LPIPS metric will be skipped. pip install lpips")
    _LPIPS_AVAILABLE = False

try:
    from skimage.metrics import structural_similarity as ssim_fn
    _SKIMAGE_AVAILABLE = True
except ImportError:
    warnings.warn("scikit-image not installed — SSIM will be skipped. pip install scikit-image")
    _SKIMAGE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Model loading (shared with evaluate.py pattern)
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device: torch.device,
               cli_args=None) -> Predictor:
    """Shared loader (models/checkpoint.py).

    The config is rebuilt from every saved field (the old hand-picked subset
    dropped use_video_conditioning and image_channels, review 1.8) and the
    key check is strict. EMA weights are used when present unless --no_ema.
    """
    print(f"[model] Loading {checkpoint_path}")
    use_ema = False if (cli_args is not None and getattr(cli_args, "no_ema", False)) else None
    model = load_predictor(checkpoint_path, device, use_ema=use_ema)
    config = model.config
    print(f"    encoder={config.encoder_type}  video={config.video_encoder_type}  "
          f"h={config.hidden_size}  layers={config.num_layers}  "
          f"weights={model.checkpoint_info['weights']}")
    return model


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def build_dataset(repo_id: str, image_key: str, action_key: str,
                  state_key: str, task_key: str, horizon: int, horizon_skip: int,
                  model: Predictor | None = None, split: str = "val"):
    data_config = LeRobotDataConfig(
        repo_id=repo_id,
        sequence_keys=[action_key, image_key],
        image_key=image_key,
        action_key=action_key,
        state_key=state_key,
        task_key=task_key,
    )
    kwargs = eval_dataset_kwargs(model, repo_id, split) if model is not None else {"augment": False}
    return create_lerobot_dataset(data_config, horizon, horizon_skip, **kwargs), data_config


def obs_to_batch(obs: Observation, device: torch.device) -> dict:
    """Wrap a single Observation into a batch dict (B=1)."""
    def _maybe(x):
        return x.unsqueeze(0).to(device) if x is not None else None
    return {
        "observation": {"image": obs.image.unsqueeze(0).to(device)},
        "actions":     _maybe(obs.action),
        "state":       _maybe(obs.state),
        "action_mask": _maybe(obs.action_mask),
        "state_mask":  _maybe(obs.state_mask),
        "secondary_images": None,
    }


def eval_indices(dataset_len: int, split_start: float, num_samples: int) -> list[int]:
    """Return evenly-spaced indices from the tail of the dataset starting at split_start.

    With a recorded held-out split the dataset already contains only val
    episodes and split_start is 0. Without one (older checkpoints) the tail
    was trained on, so it is not a held-out set (review 2.8).
    """
    start = int(dataset_len * split_start)
    pool = list(range(start, dataset_len))
    if num_samples >= len(pool):
        return pool
    step = len(pool) / num_samples
    return [pool[int(i * step)] for i in range(num_samples)]


# ---------------------------------------------------------------------------
# Single-sample prediction (N rollouts)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def predict_rollouts(
    model: Predictor,
    batch: dict,
    num_rollouts: int,
    denoise_steps: int,
    use_actions: bool = True,
) -> dict:
    """
    Run `num_rollouts` stochastic predictions for one sample.

    Returns:
        gt_latents:   [T_fut, N, C]
        gt_imgs:      [T_fut, H, W, C]  uint8
        history_imgs: [H_len, H, W, C]  uint8
        pred_latents: [R, T_fut, N, C]  — R rollouts
        pred_imgs:    [R, T_fut, H, W, C] uint8
    """
    device = next(model.parameters()).device
    h = model._horizon // model._horizon_skip

    obs = batch["observation"]
    actions = batch["actions"] if use_actions else None
    state   = batch["state"]
    action_mask = batch["action_mask"] if use_actions else None
    state_mask  = batch["state_mask"]

    # Ground truth
    gt_latents_all = model._image_encoder(obs["image"])          # [1, T_total, N, C]
    gt_latents = gt_latents_all[0, h: h * 2]                     # [T_fut, N, C]
    gt_decoded  = model._image_encoder.decode(gt_latents_all[:, h: h * 2])  # [1, T, H, W, C]
    hist_decoded = model._image_encoder.decode(gt_latents_all[:, :h])

    def _u8(t): return ((t.cpu().float().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    gt_imgs      = _u8(gt_decoded[0])    # [T_fut, H, W, C]
    history_imgs = _u8(hist_decoded[0])  # [H_len, H, W, C]

    # Stochastic rollouts
    pred_latents_list, pred_imgs_list = [], []
    for _ in range(num_rollouts):
        pl = model.predict_future(
            obs, actions=actions, state=state,
            action_mask=action_mask, state_mask=state_mask,
            decode_to_images=False,
            denoise_steps=denoise_steps,
        )  # [1, T_fut, N, C]
        decoded = model._image_encoder.decode(pl)    # [1, T_fut, H, W, C]
        pred_latents_list.append(pl[0].cpu())        # [T_fut, N, C]
        pred_imgs_list.append(_u8(decoded[0]))       # [T_fut, H, W, C]

    return {
        "gt_latents":   gt_latents.cpu(),
        "gt_imgs":      gt_imgs,
        "history_imgs": history_imgs,
        "pred_latents": torch.stack(pred_latents_list),  # [R, T_fut, N, C]
        "pred_imgs":    np.stack(pred_imgs_list),        # [R, T_fut, H, W, C]
    }


# ---------------------------------------------------------------------------
# Per-sample metrics (averaged over rollouts)
# ---------------------------------------------------------------------------

def compute_sample_metrics(result: dict, lpips_model=None) -> dict:
    """
    For one sample, compute per-timestep metrics averaged across rollouts.

    Returns a dict:
        {metric_name: {"values": [R, T] array, "mean": [T], "std": [T]}}
    """
    gt_imgs     = result["gt_imgs"]       # [T, H, W, C] uint8
    pred_imgs_r = result["pred_imgs"]     # [R, T, H, W, C] uint8
    gt_lat      = result["gt_latents"]    # [T, N, C]
    pred_lat_r  = result["pred_latents"]  # [R, T, N, C]

    R, T = pred_imgs_r.shape[:2]
    metrics = {k: np.zeros((R, T)) for k in ["PSNR", "MSE_img", "Lat_MSE", "Lat_CosSim"]}
    if _SKIMAGE_AVAILABLE:
        metrics["SSIM"] = np.zeros((R, T))
    if _LPIPS_AVAILABLE and lpips_model is not None:
        metrics["LPIPS"] = np.zeros((R, T))

    for r in range(R):
        for t in range(T):
            p = pred_imgs_r[r, t].astype(np.float32)
            g = gt_imgs[t].astype(np.float32)
            err = np.mean((p - g) ** 2)
            metrics["MSE_img"][r, t] = err
            metrics["PSNR"][r, t] = 10 * np.log10(255.0 ** 2 / (err + 1e-8))

            if _SKIMAGE_AVAILABLE:
                metrics["SSIM"][r, t] = ssim_fn(
                    g.astype(np.uint8), p.astype(np.uint8),
                    channel_axis=2, data_range=255,
                )

            if _LPIPS_AVAILABLE and lpips_model is not None:
                with torch.no_grad():
                    _dev = next(lpips_model.parameters()).device
                    p_t = torch.from_numpy(pred_imgs_r[r, t]).permute(2, 0, 1).float().to(_dev) / 127.5 - 1.0
                    g_t = torch.from_numpy(gt_imgs[t]).permute(2, 0, 1).float().to(_dev) / 127.5 - 1.0
                    metrics["LPIPS"][r, t] = lpips_model(
                        p_t.unsqueeze(0), g_t.unsqueeze(0)
                    ).item()

            # Latent metrics
            pl = pred_lat_r[r, t].float()
            gl = gt_lat[t].float()
            metrics["Lat_MSE"][r, t] = F.mse_loss(pl, gl).item()
            pf, gf = pl.reshape(-1), gl.reshape(-1)
            metrics["Lat_CosSim"][r, t] = F.cosine_similarity(
                pf.unsqueeze(0), gf.unsqueeze(0)
            ).item()

    return {
        name: {
            "values": arr,                   # [R, T]
            "mean":   arr.mean(axis=0),      # [T]
            "std":    arr.std(axis=0),       # [T]
            "best":   arr.max(axis=0) if name in ("PSNR", "SSIM", "Lat_CosSim")
                      else arr.min(axis=0),  # [T] best-of-N oracle
        }
        for name, arr in metrics.items()
    }


def aggregate_over_samples(per_sample: list[dict]) -> dict:
    """
    Average per-sample metric dicts over the eval set.

    Returns {metric: {"mean": [T], "std": [T], "best_mean": [T]}}
    where mean/std are over samples (not rollouts).
    """
    all_names = list(per_sample[0].keys())
    agg = {}
    for name in all_names:
        # Stack mean-over-rollouts for each sample → [S, T]
        means = np.stack([s[name]["mean"] for s in per_sample])  # [S, T]
        bests = np.stack([s[name]["best"] for s in per_sample])  # [S, T]
        agg[name] = {
            "mean":      means.mean(axis=0).tolist(),
            "std":       means.std(axis=0).tolist(),
            "best_mean": bests.mean(axis=0).tolist(),
        }
    return agg


# ---------------------------------------------------------------------------
# FVD
# ---------------------------------------------------------------------------

def _build_fvd_extractor(device: torch.device):
    """
    Return a callable that maps uint8 video clips [B, T, H, W, C] → feature vectors.
    Uses torchvision R3D-18 (proxy for canonical I3D-based FVD).
    """
    import torchvision.models.video as vm
    net = vm.r3d_18(weights=vm.R3D_18_Weights.DEFAULT)
    # Remove the classification head — use avgpool output as features
    net.fc = torch.nn.Identity()
    net = net.to(device).eval()

    def extract(clips_uint8: np.ndarray) -> np.ndarray:
        """clips_uint8: [B, T, H, W, C] → [B, feat_dim]"""
        B, T, H, W, C = clips_uint8.shape
        # R3D-18 needs at least 8 frames; pad by repeating last frame
        if T < 8:
            pad = np.repeat(clips_uint8[:, -1:], 8 - T, axis=1)
            clips_uint8 = np.concatenate([clips_uint8, pad], axis=1)
        # [B, T, H, W, C] → [B, C, T, H, W], float in [0, 1]
        x = torch.from_numpy(clips_uint8).float().permute(0, 4, 1, 2, 3) / 255.0
        # Resize spatial dims to 112×112 as expected by R3D-18
        B2, C2, T2, H2, W2 = x.shape
        x = x.reshape(B2 * C2 * T2, 1, H2, W2).expand(-1, 1, -1, -1)  # hack: use F.interpolate
        x_orig = torch.from_numpy(clips_uint8).float().permute(0, 4, 1, 2, 3) / 255.0
        x_r = F.interpolate(
            x_orig.reshape(B2, C2, T2, H2, W2).reshape(B2 * T2, C2, H2, W2),
            size=(112, 112), mode="bilinear", align_corners=False,
        ).reshape(B2, C2, T2, 112, 112)
        with torch.no_grad():
            feats = net(x_r.to(device)).cpu().numpy()
        return feats  # [B, feat_dim]

    return extract


def _frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """Numpy implementation of the Fréchet distance between two Gaussians."""
    from scipy.linalg import sqrtm
    diff = mu1 - mu2
    # Product of covariance matrices
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean))


def compute_fvd(real_clips: list[np.ndarray], fake_clips: list[np.ndarray],
                device: torch.device, batch_size: int = 16) -> float:
    """
    Compute FVD proxy between real and generated video clip sets.

    real_clips / fake_clips: list of [T, H, W, C] uint8 arrays.
    Requires at least ~32 clips for a stable estimate; warns if fewer.
    """
    if len(real_clips) < 32:
        warnings.warn(f"FVD computed on only {len(real_clips)} clips — may be unstable. "
                      "Recommend ≥100.")

    extractor = _build_fvd_extractor(device)

    def _extract_all(clips):
        feats = []
        for i in range(0, len(clips), batch_size):
            batch = np.stack(clips[i: i + batch_size])  # [B, T, H, W, C]
            feats.append(extractor(batch))
        return np.concatenate(feats, axis=0)  # [N, D]

    print("[fvd] Extracting real features …")
    real_feats = _extract_all(real_clips)
    print("[fvd] Extracting generated features …")
    fake_feats = _extract_all(fake_clips)

    mu_r, sigma_r = real_feats.mean(0), np.cov(real_feats, rowvar=False)
    mu_f, sigma_f = fake_feats.mean(0), np.cov(fake_feats, rowvar=False)

    fvd = _frechet_distance(mu_r, sigma_r, mu_f, sigma_f)
    print(f"[fvd] FVD = {fvd:.2f}")
    return fvd


# ---------------------------------------------------------------------------
# Goal-embedding reward evaluation
# ---------------------------------------------------------------------------

def compute_goal_reward_eval(
    model: Predictor,
    dataset,            # LeRobotTransformed
    lerobot_ds,         # raw LeRobotDataset (for episode boundaries)
    data_config,        # LeRobotDataConfig
    eval_idxs: list[int],
    device: torch.device,
    num_rollouts: int,
    denoise_steps: int,
    alpha: float = 0.5,
) -> dict:
    """
    For each eval sample, compute the goal-embedding reward on:
      - GT future frames   (upper bound)
      - Predicted frames   (mean over rollouts)
      - Random noise frames (lower bound baseline)

    Returns a dict with per-timestep mean reward lists.
    """
    encoder: VAEEncoder = model._image_encoder
    image_key = data_config.image_key

    print("[goal] Computing goal & baseline embeddings …")
    # Goal = mean of last frames; baseline = mean of first frames
    boundaries = get_episode_boundaries(lerobot_ds)

    goal_embs, base_embs = [], []
    for start, end in boundaries:
        goal_embs.append(encode_frame(encoder, lerobot_ds[end][image_key], device))
        base_embs.append(encode_frame(encoder, lerobot_ds[start][image_key], device))
    goal_emb     = torch.stack(goal_embs).mean(0)
    baseline_emb = torch.stack(base_embs).mean(0)

    def _frame_reward(frame_hwc_u8: np.ndarray) -> float:
        """Encode a uint8 [H, W, C] frame and compute regularised reward."""
        # Convert to [C, H, W] float in [0, 1] as expected by encode_frame
        t = torch.from_numpy(frame_hwc_u8).permute(2, 0, 1).float() / 255.0
        emb = encode_frame(encoder, t, device)
        return compute_regularized_reward(emb, goal_emb, baseline_emb, alpha).item()

    T = model._horizon // model._horizon_skip  # number of future timesteps

    gt_rewards   = np.zeros((len(eval_idxs), T))
    pred_rewards = np.zeros((len(eval_idxs), T))
    rand_rewards = np.zeros((len(eval_idxs), T))

    for si, idx in enumerate(tqdm(eval_idxs, desc="[goal] eval samples")):
        obs = dataset[idx]
        batch = obs_to_batch(obs, device)
        res = predict_rollouts(model, batch, num_rollouts, denoise_steps)

        def _u8(t): return ((t.cpu().float().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        for t in range(T):
            gt_rewards[si, t]   = _frame_reward(res["gt_imgs"][t])
            # Mean reward across rollouts
            pred_rewards[si, t] = np.mean([
                _frame_reward(res["pred_imgs"][r, t]) for r in range(num_rollouts)
            ])
            # Random noise baseline: random uint8 image
            rand_frame = np.random.randint(0, 256, res["gt_imgs"][t].shape, dtype=np.uint8)
            rand_rewards[si, t] = _frame_reward(rand_frame)

    return {
        "gt":        {"mean": gt_rewards.mean(0).tolist(),   "std": gt_rewards.std(0).tolist()},
        "predicted": {"mean": pred_rewards.mean(0).tolist(), "std": pred_rewards.std(0).tolist()},
        "random":    {"mean": rand_rewards.mean(0).tolist(), "std": rand_rewards.std(0).tolist()},
    }


# ---------------------------------------------------------------------------
# Ablation: actions vs no-actions
# ---------------------------------------------------------------------------

def ablation_actions(
    model: Predictor,
    dataset,
    eval_idxs: list[int],
    device: torch.device,
    num_rollouts: int,
    denoise_steps: int,
    lpips_model=None,
) -> dict:
    """Compare conditioned vs unconditioned (null action token) predictions."""
    results = {"with_actions": [], "no_actions": []}
    for label, use_actions in [("with_actions", True), ("no_actions", False)]:
        for idx in tqdm(eval_idxs, desc=f"[ablation/actions] {label}"):
            obs = dataset[idx]
            batch = obs_to_batch(obs, device)
            res = predict_rollouts(model, batch, num_rollouts, denoise_steps,
                                   use_actions=use_actions)
            results[label].append(compute_sample_metrics(res, lpips_model))
    return {
        label: aggregate_over_samples(results[label])
        for label in results
    }


# ---------------------------------------------------------------------------
# Ablation: denoising steps
# ---------------------------------------------------------------------------

def ablation_denoise_steps(
    model: Predictor,
    dataset,
    eval_idxs: list[int],
    device: torch.device,
    num_rollouts: int,
    steps_list: list[int],
    lpips_model=None,
) -> dict:
    """Compare prediction quality across different numbers of denoising steps."""
    results = {}
    for steps in steps_list:
        per_sample = []
        for idx in tqdm(eval_idxs, desc=f"[ablation/steps] steps={steps}"):
            obs = dataset[idx]
            batch = obs_to_batch(obs, device)
            res = predict_rollouts(model, batch, num_rollouts, steps)
            per_sample.append(compute_sample_metrics(res, lpips_model))
        results[str(steps)] = aggregate_over_samples(per_sample)
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

GT_COLOR   = "#5b9bd5"
PRED_COLOR = "#e07070"
HIST_COLOR = "#e8e8e8"
HIST_BORDER = "#aaaaaa"


def _make_frames_figure(history_imgs, gt_imgs, pred_imgs, title):
    """Two-row frame strip with clear section labels (reused from evaluate.py)."""
    H_len   = history_imgs.shape[0]
    T_fut   = gt_imgs.shape[0]
    total   = H_len + T_fut
    cell_px = 1.8
    label_w = 1.0
    fig_w   = label_w + total * cell_px
    fig_h   = 2 * cell_px + 1.0

    fig  = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle(title, fontsize=10, fontweight="bold", y=0.98)
    lf   = label_w / fig_w
    gs   = gridspec.GridSpec(2, total, figure=fig,
                             left=lf+0.01, right=0.99, top=0.82, bottom=0.05,
                             wspace=0.04, hspace=0.08)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(total)] for r in range(2)]

    for row in range(2):
        for c in range(total):
            ax = axes[row][c]
            is_hist = c < H_len
            ax.set_facecolor(HIST_COLOR if is_hist else "white")
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(1.2)
                sp.set_edgecolor(HIST_BORDER if is_hist else
                                 (GT_COLOR if row == 0 else PRED_COLOR))

    for row in range(2):
        for c in range(H_len):
            axes[row][c].imshow(history_imgs[c]); axes[row][c].set_xticks([]); axes[row][c].set_yticks([])
    for i, c in enumerate(range(H_len, total)):
        axes[0][c].imshow(gt_imgs[i]);   axes[0][c].set_xticks([]); axes[0][c].set_yticks([])
        axes[1][c].imshow(pred_imgs[i]); axes[1][c].set_xticks([]); axes[1][c].set_yticks([])

    for c in range(H_len):
        axes[0][c].set_title(f"t−{H_len-c}", fontsize=7, color="#555", pad=2)
    for i, c in enumerate(range(H_len, total)):
        axes[0][c].set_title(f"t+{i+1}", fontsize=7, color="#333", pad=2)

    for row, (lbl, col) in enumerate([("Ground Truth", GT_COLOR), ("Predicted", PRED_COLOR)]):
        axes[row][0].set_ylabel(lbl, fontsize=9, fontweight="bold", color=col,
                                rotation=0, ha="right", va="center", labelpad=6)

    def _banner(ax_l, ax_r, label, fc, tc):
        fig.canvas.draw()
        bl, br = ax_l.get_position(), ax_r.get_position()
        x0, x1 = bl.x0, br.x1
        y0, y1 = bl.y1 + 0.01, bl.y1 + 0.065
        fig.add_artist(matplotlib.patches.FancyBboxPatch(
            (x0, y0), x1-x0, y1-y0, boxstyle="round,pad=0.005",
            linewidth=0, facecolor=fc, transform=fig.transFigure, clip_on=False))
        fig.text((x0+x1)/2, (y0+y1)/2, label, ha="center", va="center",
                 fontsize=8, fontweight="bold", color=tc, transform=fig.transFigure)

    fig.canvas.draw()
    _banner(axes[0][0], axes[0][H_len-1], "HISTORY (context)", "#d0d0d0", "#444")
    _banner(axes[0][H_len], axes[0][-1],  "FUTURE",            "#fce4e4", "#993333")
    return fig


def plot_metrics_vs_horizon(agg: dict, output_path: Path):
    """Mean ± std curves for all metrics, with best-of-N dashed line."""
    names = list(agg.keys())
    T = len(agg[names[0]]["mean"])
    xs = np.arange(1, T + 1)
    cols = min(len(names), 4)
    rows = (len(names) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3), squeeze=False)
    fig.suptitle("Metrics vs Prediction Horizon (mean ± std over eval set)", fontsize=11, fontweight="bold")

    palette = ["#2271b5", "#e07070", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, name in enumerate(names):
        ax = axes[i // cols][i % cols]
        m  = np.array(agg[name]["mean"])
        s  = np.array(agg[name]["std"])
        b  = np.array(agg[name]["best_mean"])
        c  = palette[i % len(palette)]
        ax.plot(xs, m, color=c, marker="o", markersize=4, label="mean")
        ax.fill_between(xs, m - s, m + s, alpha=0.2, color=c)
        ax.plot(xs, b, color=c, linestyle="--", linewidth=1, label="best-of-N")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Timestep (t+)")
        ax.set_xticks(xs)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for i in range(len(names), rows * cols):
        axes[i // cols][i % cols].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_ablation_actions(ablation: dict, output_path: Path):
    """Side-by-side: with actions vs without, for PSNR and SSIM."""
    show = [k for k in ("PSNR", "SSIM", "LPIPS", "Lat_CosSim") if k in next(iter(ablation.values()))]
    fig, axes = plt.subplots(1, len(show), figsize=(len(show) * 4, 3.5))
    if len(show) == 1:
        axes = [axes]
    fig.suptitle("Ablation: Action Conditioning vs Null Token", fontsize=11, fontweight="bold")

    colors = {"with_actions": "#2271b5", "no_actions": "#e07070"}
    labels = {"with_actions": "With actions", "no_actions": "No actions (null)"}
    T = len(next(iter(next(iter(ablation.values())).values()))["mean"])
    xs = np.arange(1, T + 1)

    for ax, name in zip(axes, show):
        for key, color in colors.items():
            m = np.array(ablation[key][name]["mean"])
            s = np.array(ablation[key][name]["std"])
            ax.plot(xs, m, color=color, marker="o", markersize=4, label=labels[key])
            ax.fill_between(xs, m - s, m + s, alpha=0.15, color=color)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Timestep (t+)")
        ax.set_xticks(xs)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_ablation_denoise(ablation: dict, output_path: Path):
    """One line per denoising step count; show PSNR (or first available metric)."""
    primary = next(k for k in ("PSNR", "SSIM", "Lat_CosSim") if k in next(iter(ablation.values())))
    T = len(next(iter(next(iter(ablation.values())).values()))["mean"])
    xs = np.arange(1, T + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.suptitle(f"Ablation: Denoising Steps vs Quality ({primary})", fontsize=11, fontweight="bold")

    cmap = plt.cm.viridis
    steps_list = sorted(ablation.keys(), key=int)
    for i, steps in enumerate(steps_list):
        m = np.array(ablation[steps][primary]["mean"])
        c = cmap(i / max(len(steps_list) - 1, 1))
        ax.plot(xs, m, color=c, marker="o", markersize=4, label=f"{steps} steps")

    ax.set_xlabel("Timestep (t+)")
    ax.set_ylabel(primary)
    ax.set_xticks(xs)
    ax.legend(title="Denoise steps", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_goal_reward(reward_data: dict, output_path: Path, alpha: float):
    """Three lines: GT, predicted, random-noise baseline."""
    T  = len(reward_data["gt"]["mean"])
    xs = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.suptitle(f"Goal-Embedding Reward on Predicted vs GT Frames (α={alpha})",
                 fontsize=11, fontweight="bold")

    styles = {
        "gt":        ("#2271b5", "Ground Truth"),
        "predicted": ("#e07070", "Predicted"),
        "random":    ("#aaaaaa", "Random noise"),
    }
    for key, (color, label) in styles.items():
        m = np.array(reward_data[key]["mean"])
        s = np.array(reward_data[key]["std"])
        ax.plot(xs, m, color=color, marker="o", markersize=4, label=label)
        ax.fill_between(xs, m - s, m + s, alpha=0.15, color=color)

    ax.set_xlabel("Timestep (t+)")
    ax.set_ylabel("Regularized reward")
    ax.set_xticks(xs)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_summary_table(agg: dict, fvd: float | None, output_path: Path):
    """Single-figure summary table: mean metric (averaged over all timesteps)."""
    rows, row_labels = [], []
    for name, vals in agg.items():
        m_t = np.array(vals["mean"])
        s_t = np.array(vals["std"])
        b_t = np.array(vals["best_mean"])
        rows.append([
            f"{m_t.mean():.4f} ± {s_t.mean():.4f}",
            f"{b_t.mean():.4f}",
        ])
        row_labels.append(name)
    if fvd is not None:
        rows.append([f"{fvd:.2f}", "—"])
        row_labels.append("FVD (↓)")

    col_labels = ["Mean ± Std (over horizon & samples)", "Best-of-N mean"]
    fig, ax = plt.subplots(figsize=(8, len(rows) * 0.55 + 1.2))
    ax.axis("off")
    ax.set_title("Evaluation Summary", fontsize=12, fontweight="bold", pad=14)
    tbl = ax.table(cellText=rows, rowLabels=row_labels, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.6)
    for c in range(len(col_labels)):
        tbl[0, c].set_facecolor("#d4e6f1")
    plt.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="HALlucinator full evaluation suite")
    # Checkpoint + dataset
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo_id", default="HuggingFaceVLA/libero")
    p.add_argument("--image_key", default="observation.images.image")
    p.add_argument("--action_key", default="action")
    p.add_argument("--state_key", default="observation.state")
    p.add_argument("--task_key", default="task")
    # Eval settings
    p.add_argument("--num_eval_samples", type=int, default=100,
                   help="Number of samples from the held-out split to evaluate")
    p.add_argument("--split", choices=["val", "tail"], default="val",
                   help="val: the checkpoint's held-out episodes (falls back to tail when the "
                        "checkpoint has no recorded split); tail: legacy --split_start tail")
    p.add_argument("--split_start", type=float, default=0.8,
                   help="tail split: fraction of the dataset where the tail starts. Note: older "
                        "checkpoints trained on 100%% of the data, so the tail is not held out")
    p.add_argument("--no_ema", action="store_true",
                   help="Use raw weights even if the checkpoint contains EMA weights")
    p.add_argument("--num_rollouts", type=int, default=5,
                   help="Stochastic rollouts per sample (for mean ± std and best-of-N)")
    p.add_argument("--denoise_steps", type=int, default=20)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--horizon_skip", type=int, default=3)
    # Ablation settings
    p.add_argument("--ablation_denoise_steps", type=int, nargs="+", default=[5, 12, 20, 50],
                   help="Denoising step counts to sweep in ablation")
    p.add_argument("--ablation_num_samples", type=int, default=30,
                   help="Samples to use for ablations (smaller than main eval for speed)")
    # Goal reward
    p.add_argument("--goal_alpha", type=float, default=0.5)
    p.add_argument("--skip_goal_reward", action="store_true",
                   help="Skip goal-embedding reward evaluation (requires raw LeRobotDataset access)")
    # FVD
    p.add_argument("--skip_fvd", action="store_true",
                   help="Skip FVD computation (requires scipy + torchvision video models)")
    # Output
    p.add_argument("--output_dir", default="full_eval_output")
    p.add_argument("--num_frame_samples", type=int, default=4,
                   help="Number of samples for which to save frame-comparison figures")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Model ----
    model = load_model(args.checkpoint, device, cli_args=args)

    # ---- Dataset ----
    print(f"[data] Building dataset: {args.repo_id}")
    has_split = bool((model.checkpoint_info.get("data_split") or {}).get(args.repo_id))
    use_val = args.split == "val" and has_split
    if args.split == "val" and not has_split:
        print("[data] WARNING: checkpoint has no held-out split; using the --split_start tail, "
              "which was part of the training data")
    dataset, data_config = build_dataset(
        args.repo_id, args.image_key, args.action_key,
        args.state_key, args.task_key, model.config.horizon, model.config.horizon_skip,
        model=model, split="val" if use_val else "all",
    )
    print(f"       {len(dataset)} samples total")

    split_start = 0.0 if use_val else args.split_start
    eval_idxs = eval_indices(len(dataset), split_start, args.num_eval_samples)
    ablation_idxs = eval_idxs[:args.ablation_num_samples]
    print(f"       Eval split: {len(eval_idxs)} samples (indices {eval_idxs[0]}–{eval_idxs[-1]})")

    # ---- LPIPS model ----
    lpips_model = None
    if _LPIPS_AVAILABLE:
        lpips_model = lpips_lib.LPIPS(net="alex").to(device).eval()

    # ===========================================================
    # 1. Main evaluation loop
    # ===========================================================
    print("\n[eval] Main evaluation loop …")
    per_sample_metrics = []
    real_clips, fake_clips = [], []  # for FVD

    for si, idx in enumerate(tqdm(eval_idxs, desc="[eval]")):
        obs = dataset[idx]
        batch = obs_to_batch(obs, device)
        res = predict_rollouts(model, batch, args.num_rollouts, args.denoise_steps)
        per_sample_metrics.append(compute_sample_metrics(res, lpips_model))

        # Collect clips for FVD (use first rollout)
        if not args.skip_fvd:
            real_clips.append(res["gt_imgs"])         # [T, H, W, C]
            fake_clips.append(res["pred_imgs"][0])    # [T, H, W, C]

        # Save frame comparison figures for the first K samples
        if si < args.num_frame_samples:
            fig = _make_frames_figure(
                res["history_imgs"], res["gt_imgs"], res["pred_imgs"][0],
                title=f"Sample {idx}",
            )
            fig.savefig(out / f"frames_sample_{idx}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)

    agg_metrics = aggregate_over_samples(per_sample_metrics)

    # ===========================================================
    # 2. FVD
    # ===========================================================
    fvd_score = None
    if not args.skip_fvd:
        try:
            fvd_score = compute_fvd(real_clips, fake_clips, device)
        except Exception as e:
            warnings.warn(f"FVD failed: {e}")

    # ===========================================================
    # 3. Goal-embedding reward
    # ===========================================================
    goal_reward_data = None
    if not args.skip_goal_reward:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            lerobot_ds = LeRobotDataset(args.repo_id)
            goal_reward_data = compute_goal_reward_eval(
                model, dataset, lerobot_ds, data_config,
                eval_idxs[:min(50, len(eval_idxs))],  # cap at 50 for speed
                device, args.num_rollouts, args.denoise_steps, args.goal_alpha,
            )
        except Exception as e:
            warnings.warn(f"Goal reward evaluation failed: {e}")

    # ===========================================================
    # 4. Ablation: action conditioning
    # ===========================================================
    print("\n[ablation] Action conditioning …")
    abl_actions = ablation_actions(
        model, dataset, ablation_idxs, device, args.num_rollouts, args.denoise_steps, lpips_model,
    )

    # ===========================================================
    # 5. Ablation: denoising steps
    # ===========================================================
    print("\n[ablation] Denoising steps …")
    abl_denoise = ablation_denoise_steps(
        model, dataset, ablation_idxs, device,
        num_rollouts=2,  # fewer rollouts for speed in ablation
        steps_list=args.ablation_denoise_steps,
        lpips_model=lpips_model,
    )

    # ===========================================================
    # Figures
    # ===========================================================
    print("\n[plot] Generating figures …")
    plot_metrics_vs_horizon(agg_metrics,  out / "metrics_vs_horizon.png")
    plot_ablation_actions(abl_actions,    out / "ablation_actions.png")
    plot_ablation_denoise(abl_denoise,    out / "ablation_denoise.png")
    plot_summary_table(agg_metrics, fvd_score, out / "summary_table.png")
    if goal_reward_data:
        plot_goal_reward(goal_reward_data, out / "goal_reward.png", args.goal_alpha)

    # ===========================================================
    # JSON dump
    # ===========================================================
    results = {
        "eval_config": {
            "checkpoint":       args.checkpoint,
            "repo_id":          args.repo_id,
            "num_eval_samples": len(eval_idxs),
            "num_rollouts":     args.num_rollouts,
            "denoise_steps":    args.denoise_steps,
            "split":            "val_episodes" if use_val else f"tail_from_{args.split_start}",
            "split_start":      split_start,
        },
        "provenance":     provenance(model=model, args=args),
        "metrics":        agg_metrics,
        "fvd":            fvd_score,
        "goal_reward":    goal_reward_data,
        "ablation_actions": {
            k: {name: {"mean": v["mean"], "std": v["std"]}
                for name, v in agg.items()}
            for k, agg in abl_actions.items()
        },
        "ablation_denoise": {
            steps: {name: {"mean": v["mean"], "std": v["std"]}
                    for name, v in agg.items()}
            for steps, agg in abl_denoise.items()
        },
    }
    json_path = out / "results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {json_path}")

    # ===========================================================
    # Console summary
    # ===========================================================
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for name, vals in agg_metrics.items():
        m = np.mean(vals["mean"])
        s = np.mean(vals["std"])
        b = np.mean(vals["best_mean"])
        print(f"  {name:<16}  mean={m:.4f} ± {s:.4f}   best-of-{args.num_rollouts}={b:.4f}")
    if fvd_score is not None:
        print(f"  {'FVD':<16}  {fvd_score:.2f}")
    if goal_reward_data:
        gm = np.mean(goal_reward_data["gt"]["mean"])
        pm = np.mean(goal_reward_data["predicted"]["mean"])
        rm = np.mean(goal_reward_data["random"]["mean"])
        print(f"\n  Goal reward:  GT={gm:.4f}  Predicted={pm:.4f}  Random={rm:.4f}")
        print(f"  Gap (GT - Predicted) = {gm - pm:.4f}")
    print(f"\n[✓] All outputs in {out}/")


if __name__ == "__main__":
    main()
