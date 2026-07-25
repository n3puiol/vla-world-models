"""
Evaluation script: load a pretrained model, sample an episode, predict future,
and generate visual comparisons between predicted and ground-truth latents/images.

Usage:
    python scripts/evaluate.py \
        --checkpoint /path/to/checkpoint.pt \
        --repo_id HuggingFaceVLA/libero \
        --image_key observation.images.image \
        --output_dir eval_output \
        [--sample_idx 0] \
        [--horizon 15] \
        [--horizon_skip 3] \
        [--denoise_steps 20] \
        [--device cuda]
"""

import argparse
import sys
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches
import numpy as np
import torch
import torch.nn.functional as F

# Make sure project root is on the path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.loader import LeRobotTransformed, create_lerobot_dataset
from data.utils import LeRobotDataConfig, Observation
from models import Predictor, PredictorConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Convert a [-1, 1] float tensor of shape (..., H, W, C) to uint8 ndarray."""
    arr = tensor.detach().cpu().float().numpy()
    arr = ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return arr


def _latent_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """
    Compute per-timestep metrics between predicted and GT latents.

    Both tensors: [T, N, C] (single sample, no batch dim).
    Returns a dict of lists (one value per timestep).
    """
    T = pred.shape[0]
    mse, cos_sim, l1 = [], [], []
    for t in range(T):
        p, g = pred[t].float(), gt[t].float()
        mse.append(F.mse_loss(p, g).item())
        # cosine similarity over flattened spatial+channel dims
        p_flat = p.reshape(-1)
        g_flat = g.reshape(-1)
        cos_sim.append(F.cosine_similarity(p_flat.unsqueeze(0), g_flat.unsqueeze(0)).item())
        l1.append((p - g).abs().mean().item())
    return {"MSE": mse, "Cosine Sim": cos_sim, "L1": l1}


def _image_metrics(pred_imgs: np.ndarray, gt_imgs: np.ndarray) -> dict:
    """
    Compute per-timestep image metrics.

    Both arrays: [T, H, W, C] uint8.
    """
    T = pred_imgs.shape[0]
    mse, psnr, l1 = [], [], []
    for t in range(T):
        p = pred_imgs[t].astype(np.float32)
        g = gt_imgs[t].astype(np.float32)
        err = np.mean((p - g) ** 2)
        mse.append(err)
        psnr.append(10 * np.log10(255.0 ** 2 / (err + 1e-8)))
        l1.append(np.mean(np.abs(p - g)))
    return {"MSE": mse, "PSNR (dB)": psnr, "L1": l1}


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_image_strip(axes_row, images: np.ndarray, label: str, color: str):
    """Fill a row of axes with images, with a row label on the first cell."""
    T = images.shape[0]
    for t in range(T):
        ax = axes_row[t]
        ax.imshow(images[t])
        ax.axis("off")
        if t == 0:
            ax.set_ylabel(label, fontsize=9, color=color, rotation=0,
                          ha="right", va="center", labelpad=60)


def _make_frames_figure(
    history_imgs: np.ndarray,   # [H_len, H, W, C]
    gt_imgs: np.ndarray,        # [T_fut, H, W, C]
    pred_imgs: np.ndarray,      # [T_fut, H, W, C]
    title: str,
) -> plt.Figure:
    """
    Two-row image strip with clear history / future and GT / Predicted labelling.

    Layout (each cell = one frame):

        [row label] | t-H .. t-1  ||  t+1 .. t+T
        ────────────────────────────────────────────
        GT          | history     ||  GT future
        Predicted   | history     ||  predicted future
                      ^^^^^^^^^       ^^^^^^^^^^^^
                      grey bg         white bg
    """
    H_len = history_imgs.shape[0]
    T_fut = gt_imgs.shape[0]
    total_cols = H_len + T_fut

    cell_px = 1.8          # inches per cell
    row_label_w = 1.0      # inches for the row-label column
    section_sep = 0.18     # extra gap between history and future sections (inches)

    fig_w = row_label_w + total_cols * cell_px + section_sep
    fig_h = 2 * cell_px + 1.0          # 2 image rows + room for header labels

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)

    # --- Section header annotations (history / future) above the image grid ---
    # We use figure-level text; positions are approximate and adjusted after layout.

    # Build axes via GridSpec so we can control spacing precisely
    # left margin accounts for the row-label column
    left_frac = row_label_w / fig_w
    gs = gridspec.GridSpec(
        2, total_cols,
        figure=fig,
        left=left_frac + 0.01,
        right=0.99,
        top=0.82,
        bottom=0.05,
        wspace=0.04,
        hspace=0.08,
    )

    axes = [[fig.add_subplot(gs[r, c]) for c in range(total_cols)] for r in range(2)]

    # --- Background shading: light grey for history, white for future ---
    HIST_COLOR = "#e8e8e8"
    HIST_BORDER = "#aaaaaa"
    PRED_BORDER_COLOR = "#e07070"   # tomato border on predicted future cells
    GT_BORDER_COLOR   = "#5b9bd5"   # blue border on GT future cells

    for row in range(2):
        for c in range(total_cols):
            ax = axes[row][c]
            is_history = c < H_len
            bg = HIST_COLOR if is_history else "white"
            ax.set_facecolor(bg)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.2)
                if is_history:
                    spine.set_edgecolor(HIST_BORDER)
                elif row == 0:
                    spine.set_edgecolor(GT_BORDER_COLOR)
                else:
                    spine.set_edgecolor(PRED_BORDER_COLOR)

    # --- Fill images ---
    for row in range(2):
        for c in range(H_len):
            axes[row][c].imshow(history_imgs[c])
            axes[row][c].set_xticks([])
            axes[row][c].set_yticks([])

    for i, c in enumerate(range(H_len, total_cols)):
        axes[0][c].imshow(gt_imgs[i])
        axes[0][c].set_xticks([])
        axes[0][c].set_yticks([])
        axes[1][c].imshow(pred_imgs[i])
        axes[1][c].set_xticks([])
        axes[1][c].set_yticks([])

    # --- Timestep labels across the top ---
    for c in range(H_len):
        axes[0][c].set_title(f"t−{H_len - c}", fontsize=7, color="#555555", pad=2)
    for i, c in enumerate(range(H_len, total_cols)):
        axes[0][c].set_title(f"t+{i + 1}", fontsize=7, color="#333333", pad=2)

    # --- Row labels (left of grid, vertically centred per row) ---
    row_labels = [
        ("Ground Truth", GT_BORDER_COLOR),
        ("Predicted",    PRED_BORDER_COLOR),
    ]
    for row, (lbl, col) in enumerate(row_labels):
        # Use the first axis of each row as anchor
        ax0 = axes[row][0]
        ax0.set_ylabel(lbl, fontsize=9, fontweight="bold", color=col,
                       rotation=0, ha="right", va="center", labelpad=6)

    # --- Section header banners: "HISTORY" and "FUTURE" centred above each section ---
    # Compute x-positions in figure coordinates using axis positions
    # (done after layout, so we add them as figure text using axes bbox)
    def _section_banner(ax_left, ax_right, label, facecolor, textcolor):
        """Draw a filled rectangle banner above the given axes range."""
        # Get bounding boxes in figure coords
        bbox_l = ax_left.get_position()
        bbox_r = ax_right.get_position()
        x0 = bbox_l.x0
        x1 = bbox_r.x1
        y0 = bbox_r.y1 + 0.01
        y1 = y0 + 0.055
        rect = matplotlib.patches.FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0,
            boxstyle="round,pad=0.005",
            linewidth=0,
            facecolor=facecolor,
            transform=fig.transFigure,
            clip_on=False,
        )
        fig.add_artist(rect)
        fig.text(
            (x0 + x1) / 2, (y0 + y1) / 2, label,
            ha="center", va="center",
            fontsize=8, fontweight="bold", color=textcolor,
            transform=fig.transFigure,
        )

    # Draw banners after figure is laid out
    fig.canvas.draw()   # force layout so get_position() is accurate
    _section_banner(axes[0][0],        axes[0][H_len - 1], "HISTORY (context)",  "#d0d0d0", "#444444")
    _section_banner(axes[0][H_len],    axes[0][-1],        "FUTURE (predicted)", "#fce4e4", "#993333")

    return fig


def _make_metrics_table_figure(metrics: dict, title: str, fmt: str = ".4f") -> plt.Figure:
    """
    Render a per-timestep metrics dict as a matplotlib table figure.

    metrics: {metric_name: [val_t0, val_t1, ...]}
    """
    metric_names = list(metrics.keys())
    T = len(next(iter(metrics.values())))
    timestep_labels = [f"t+{t+1}" for t in range(T)]

    # Build 2-D array: rows = metrics, cols = timesteps + mean column
    rows = []
    col_labels = timestep_labels + ["Mean"]
    for name in metric_names:
        vals = metrics[name]
        row = [f"{v:{fmt}}" for v in vals] + [f"{np.mean(vals):{fmt}}"]
        rows.append(row)

    fig, ax = plt.subplots(figsize=(max(6, T * 1.1 + 2), len(metric_names) * 0.55 + 1.2))
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    tbl = ax.table(
        cellText=rows,
        rowLabels=metric_names,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.5)

    # Highlight mean column
    for r in range(len(metric_names)):
        cell = tbl[r + 1, T]  # +1 because row 0 is header
        cell.set_facecolor("#d4e6f1")

    plt.tight_layout()
    return fig


def _make_combined_metrics_figure(
    latent_metrics: dict,
    image_metrics: dict,
) -> plt.Figure:
    """Line plots of latent-space and image-space metrics over time."""
    all_metrics = [
        ("Latent Space", latent_metrics),
        ("Image Space", image_metrics),
    ]
    n_panels = sum(len(m) for _, m in all_metrics)
    T = len(next(iter(latent_metrics.values())))
    xs = range(1, T + 1)

    fig, axes = plt.subplots(2, max(len(latent_metrics), len(image_metrics)),
                             figsize=(14, 6), squeeze=False)
    fig.suptitle("Metrics Over Prediction Horizon", fontsize=12, fontweight="bold")

    colors = ["steelblue", "tomato", "seagreen", "darkorange"]

    for group_idx, (group_name, mdict) in enumerate(all_metrics):
        for col_idx, (name, vals) in enumerate(mdict.items()):
            ax = axes[group_idx, col_idx]
            ax.plot(xs, vals, marker="o", color=colors[col_idx % len(colors)])
            ax.set_title(f"{group_name} — {name}", fontsize=9)
            ax.set_xlabel("Timestep")
            ax.set_xticks(list(xs))
            ax.grid(True, alpha=0.3)

        # Hide unused subplots in this row
        for col_idx in range(len(mdict), axes.shape[1]):
            axes[group_idx, col_idx].set_visible(False)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="HALlucinator evaluation script")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--repo_id", default="HuggingFaceVLA/libero",
                        help="HuggingFace dataset repo ID")
    parser.add_argument("--image_key", default="observation.images.image",
                        help="Dataset key for the primary camera images")
    parser.add_argument("--action_key", default="action", help="Dataset key for actions")
    parser.add_argument("--state_key", default="observation.state",
                        help="Dataset key for robot state")
    parser.add_argument("--task_key", default="task", help="Dataset key for task description")
    parser.add_argument("--sample_idx", type=int, default=0,
                        help="Global frame index in the (concatenated) dataset to evaluate. "
                             "Ignored if --episode_idx is set.")
    parser.add_argument("--episode_idx", type=int, default=None,
                        help="If set, select sample by episode + frame-within-episode instead "
                             "of by global index.")
    parser.add_argument("--frame_in_episode", type=int, default=0,
                        help="Frame offset within the chosen episode (only used with --episode_idx).")
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--horizon_skip", type=int, default=3)
    parser.add_argument("--denoise_steps", type=int, default=20,
                        help="Number of denoising steps for inference")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", default="eval_output",
                        help="Directory to save output figures")
    # Model architecture overrides (defaults match PredictorConfig)
    parser.add_argument("--hidden_size", type=int, default=1024)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--vae_repo", default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--vjepa_repo", default="facebook/vjepa2-vitl-fpc64-256")
    parser.add_argument("--encoder_type", default="vae",
                        choices=["vae", "cnn", "smolvla", "xvla", "pi05"])
    parser.add_argument("--video_encoder_type", default="vjepa2",
                        choices=["vjepa2", "dinov3"])
    parser.add_argument("--no_ema", action="store_true",
                        help="Use raw weights even if the checkpoint contains EMA weights")
    parser.add_argument("--video_backend", default=None,
                        help="LeRobot video decode backend (e.g. pyav); default uses torchcodec")
    return parser.parse_args()


def load_model(args, device: torch.device) -> Predictor:
    print(f"[*] Loading model from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Reconstruct config from checkpoint if available
    if "config" in checkpoint:
        saved = checkpoint["config"]
        model_cfg_dict = saved.get("model_config", {})
        config = PredictorConfig(
            hidden_size=model_cfg_dict.get("hidden_size", args.hidden_size),
            num_heads=model_cfg_dict.get("num_heads", args.num_heads),
            num_layers=model_cfg_dict.get("num_layers", args.num_layers),
            horizon=model_cfg_dict.get("horizon", args.horizon),
            horizon_skip=model_cfg_dict.get("horizon_skip", args.horizon_skip),
            num_denoise_steps=model_cfg_dict.get("num_denoise_steps", 12),
            vae_repo=model_cfg_dict.get("vae_repo", args.vae_repo),
            vjepa_repo=model_cfg_dict.get("vjepa_repo", args.vjepa_repo),
            encoder_type=model_cfg_dict.get("encoder_type", args.encoder_type),
            video_encoder_type=model_cfg_dict.get("video_encoder_type", args.video_encoder_type),
            max_action_dim=model_cfg_dict.get("max_action_dim", 32),
            max_state_dim=model_cfg_dict.get("max_state_dim", 32),
            image_channels=model_cfg_dict.get("image_channels", 4),
            cnn_base_channels=model_cfg_dict.get("cnn_base_channels", 32),
            use_video_conditioning=model_cfg_dict.get("use_video_conditioning", True),
        )
        print(f"    Reconstructed PredictorConfig from checkpoint metadata.")
    else:
        config = PredictorConfig(
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            horizon=args.horizon,
            horizon_skip=args.horizon_skip,
            vae_repo=args.vae_repo,
            vjepa_repo=args.vjepa_repo,
            encoder_type=args.encoder_type,
            video_encoder_type=args.video_encoder_type,
        )
        print("    No config in checkpoint; using CLI defaults.")

    model = Predictor(config).to(device)
    model.eval()

    state_dict = checkpoint["model_state_dict"]
    # Strip _orig_mod. prefix from torch.compile checkpoints
    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k] = v

    # Prefer EMA weights when available (better sample quality)
    if "ema_shadow" in checkpoint and not args.no_ema:
        ema = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in checkpoint["ema_shadow"].items()
        }
        cleaned.update(ema)
        print(f"    Applied EMA weights ({len(ema)} tensors).")

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected}")
    if missing:
        print(f"    {len(missing)} keys not in checkpoint (using pretrained init).")

    print(f"    Model loaded. Encoder: {config.encoder_type}, "
          f"video encoder: {config.video_encoder_type}")
    return model


def load_sample(args, device: torch.device):
    """Return a single batch dict with batch_size=1."""
    data_config = LeRobotDataConfig(
        repo_id=args.repo_id,
        sequence_keys=[args.action_key, args.image_key],
        image_key=args.image_key,
        action_key=args.action_key,
        state_key=args.state_key,
        task_key=args.task_key,
    )
    dataset = cast(
        LeRobotTransformed,
        create_lerobot_dataset(
            data_config, args.horizon, args.horizon_skip,
            video_backend=args.video_backend,
        ),
    )

    if args.episode_idx is not None:
        episodes = dataset.dataset.meta.episodes
        ep_from = int(episodes["dataset_from_index"][args.episode_idx])
        ep_to = int(episodes["dataset_to_index"][args.episode_idx])
        ep_len = ep_to - ep_from
        if not (0 <= args.frame_in_episode < ep_len):
            raise ValueError(
                f"--frame_in_episode={args.frame_in_episode} out of range for "
                f"episode {args.episode_idx} (length {ep_len})"
            )
        sample_idx = ep_from + args.frame_in_episode
        print(f"[*] Loading dataset {args.repo_id}, episode {args.episode_idx} "
              f"frame {args.frame_in_episode} (global index {sample_idx})")
    else:
        sample_idx = args.sample_idx % len(dataset)
        print(f"[*] Loading dataset {args.repo_id}, sample index {sample_idx}")

    obs: Observation = dataset[sample_idx]

    # Wrap single sample into batch dict (batch_size=1)
    batch = {
        "observation": {"image": obs.image.unsqueeze(0).to(device)},
        "actions": obs.action.unsqueeze(0).to(device) if obs.action is not None else None,
        "state": obs.state.unsqueeze(0).to(device) if obs.state is not None else None,
        "action_mask": obs.action_mask.unsqueeze(0).to(device) if obs.action_mask is not None else None,
        "state_mask": obs.state_mask.unsqueeze(0).to(device) if obs.state_mask is not None else None,
        "secondary_images": None,
    }
    print(f"    Sample loaded. Image sequence shape: {obs.image.shape}")
    if obs.action is not None:
        print(f"    Action shape: {obs.action.shape}")
    return batch


@torch.inference_mode()
def run_evaluation(model: Predictor, batch: dict, args):
    device = next(model.parameters()).device
    h = args.horizon // args.horizon_skip

    observation = batch["observation"]
    actions = batch["actions"]
    state = batch["state"]
    action_mask = batch["action_mask"]
    state_mask = batch["state_mask"]

    # --- Ground-truth latents ---
    print("[*] Encoding ground-truth frames into latent space …")
    gt_latents_all = model._image_encoder(observation["image"])  # [1, T_total, N, C]
    gt_latents_future = gt_latents_all[0, h: h * 2]              # [T_fut, N, C]

    # --- Predicted latents ---
    print(f"[*] Running flow-matching inference ({args.denoise_steps} steps) …")
    pred_latents = model.predict_future(
        observation,
        actions=actions,
        state=state,
        action_mask=action_mask,
        state_mask=state_mask,
        decode_to_images=False,
        denoise_steps=args.denoise_steps,
    )  # [1, T_fut, N, C]
    pred_latents_future = pred_latents[0]  # [T_fut, N, C]

    # --- Decode to images ---
    print("[*] Decoding latents to images …")
    # Decode GT future
    gt_decoded = model._image_encoder.decode(gt_latents_all[:, h: h * 2])  # [1, T_fut, H, W, C]
    # Decode predicted future
    pred_decoded = model._image_encoder.decode(pred_latents)                # [1, T_fut, H, W, C]

    # History frames (decoded from latents for consistent rendering)
    history_decoded = model._image_encoder.decode(gt_latents_all[:, :h])   # [1, H_len, H, W, C]

    # Convert to uint8 numpy
    gt_imgs = _to_uint8(gt_decoded[0])        # [T_fut, H, W, C]
    pred_imgs = _to_uint8(pred_decoded[0])     # [T_fut, H, W, C]
    history_imgs = _to_uint8(history_decoded[0])  # [H_len, H, W, C]

    return {
        "gt_latents": gt_latents_future.cpu(),       # [T_fut, N, C]
        "pred_latents": pred_latents_future.cpu(),   # [T_fut, N, C]
        "gt_imgs": gt_imgs,
        "pred_imgs": pred_imgs,
        "history_imgs": history_imgs,
    }


def main():
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model ----
    model = load_model(args, device)

    # ---- Load sample ----
    batch = load_sample(args, device)

    # ---- Run evaluation ----
    results = run_evaluation(model, batch, args)

    T_fut = results["gt_imgs"].shape[0]
    print(f"[*] Prediction horizon: {T_fut} frames")

    # ---- Compute metrics ----
    lat_metrics = _latent_metrics(results["pred_latents"], results["gt_latents"])
    img_metrics = _image_metrics(results["pred_imgs"], results["gt_imgs"])

    # Print summary table to stdout
    print("\n=== Latent Space Metrics ===")
    header = f"{'Metric':<14}" + "".join(f"  t+{t+1:>2}" for t in range(T_fut)) + "   Mean"
    print(header)
    print("-" * len(header))
    for name, vals in lat_metrics.items():
        row = f"{name:<14}" + "".join(f"  {v:>5.4f}" for v in vals) + f"  {np.mean(vals):>5.4f}"
        print(row)

    print("\n=== Image Space Metrics ===")
    print(header)
    print("-" * len(header))
    for name, vals in img_metrics.items():
        row = f"{name:<14}" + "".join(f"  {v:>6.2f}" for v in vals) + f"  {np.mean(vals):>6.2f}"
        print(row)

    # ---- Generate figures ----
    print("\n[*] Generating figures …")

    # 1. Frame strip: history + GT + predicted
    fig_frames = _make_frames_figure(
        results["history_imgs"],
        results["gt_imgs"],
        results["pred_imgs"],
        title=(
            f"Prediction vs Ground Truth — sample {args.episode_idx}"
            if args.episode_idx is not None
            else f"Prediction vs Ground Truth — sample {args.sample_idx}"
        ),
    )
    frames_path = output_dir / "frames_comparison.png"
    fig_frames.savefig(frames_path, dpi=120, bbox_inches="tight")
    plt.close(fig_frames)
    print(f"    Saved: {frames_path}")

    # 2. Latent metrics table
    fig_lat_table = _make_metrics_table_figure(
        lat_metrics,
        title="Latent Space: Predicted vs GT",
        fmt=".4f",
    )
    lat_table_path = output_dir / "latent_metrics_table.png"
    fig_lat_table.savefig(lat_table_path, dpi=120, bbox_inches="tight")
    plt.close(fig_lat_table)
    print(f"    Saved: {lat_table_path}")

    # 3. Image metrics table
    fig_img_table = _make_metrics_table_figure(
        img_metrics,
        title="Image Space: Decoded Predicted vs GT",
        fmt=".2f",
    )
    img_table_path = output_dir / "image_metrics_table.png"
    fig_img_table.savefig(img_table_path, dpi=120, bbox_inches="tight")
    plt.close(fig_img_table)
    print(f"    Saved: {img_table_path}")

    # 4. Combined line-plot metrics over time
    fig_lines = _make_combined_metrics_figure(lat_metrics, img_metrics)
    lines_path = output_dir / "metrics_over_time.png"
    fig_lines.savefig(lines_path, dpi=120, bbox_inches="tight")
    plt.close(fig_lines)
    print(f"    Saved: {lines_path}")

    print(f"\n[✓] All outputs written to {output_dir}/")


if __name__ == "__main__":
    main()
