"""
Plot reward curves for N episodes side by side, one column per reward type.

Usage:
    python reward/plot_rewards.py --episodes 0 1 2 --skip 5 --alpha 0.5 \
        --embeddings reward_estimation_embeddings \
        --output reward_estimation_embeddings/plots/compare.png

The script loads precomputed goal/baseline embeddings (produced by
goal_embedding.py mode=compute) and evaluates three reward signals:

  1. Cosine similarity   – cos(state_emb, goal_emb)
  2. L2 distance         – ||state_emb - goal_emb||  (lower = better)
  3. Regularized reward  – Goal-Baseline regularized reward (Definition 1, VLM-RMs)
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow importing from project root (models/, etc.)
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from omegaconf import OmegaConf

def _load_config(config_path: Path, config_dir: Path | None = None) -> "OmegaConf":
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

REWARD_SPECS = [
    {
        "name": "Regularized Reward",
        "key": "regularized",
        "fn": None,  # needs alpha — handled specially
        "ylabel": " ",
    },
]


def compute_rewards_for_episode(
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
) -> dict[str, tuple[list[int], list[float]]]:
    """Return {reward_key: (steps, values)} for every reward type."""
    results = {spec["key"]: ([], []) for spec in REWARD_SPECS}

    for i in range(ep_start, ep_end + 1, skip):
        frame = dataset[i][image_key]
        state_emb = encode_frame(encoder, frame, device)
        step = i - ep_start

        results["regularized"][0].append(step)
        results["regularized"][1].append(
            compute_regularized_reward(state_emb, goal_emb, baseline_emb, alpha).item()
        )

    return results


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", nargs="+", type=int, required=True,
                        help="Episode indices to plot (e.g. --episodes 0 1 2)")
    parser.add_argument("--skip", type=int, default=5,
                        help="Frame stride within each episode (default: 5)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Regularization weight for regularized reward (default: 0.5)")
    parser.add_argument("--embeddings", type=Path, default=Path("reward_estimation_embeddings"),
                        help="Directory containing goal_embedding.pt and baseline_embedding.pt")
    parser.add_argument("--config", type=Path, default=Path("configs/goal_embedding.yaml"),
                        help="Hydra config file (used to build encoder + load dataset)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output PNG path (default: <embeddings>/plots/compare_epN.png)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Load config manually by recursively resolving Hydra-style defaults.
    cfg = _load_config(args.config)

    # Load embeddings
    goal_path = args.embeddings / "goal_embedding.pt"
    baseline_path = args.embeddings / "baseline_embedding.pt"
    if not goal_path.exists() or not baseline_path.exists():
        parser.error(
            f"Embeddings not found in {args.embeddings}. "
            "Run goal_embedding.py with mode=compute first."
        )
    goal_emb = torch.load(goal_path, map_location=device, weights_only=True)
    baseline_emb = torch.load(baseline_path, map_location=device, weights_only=True)
    log.info(f"Loaded embeddings (shape: {goal_emb.shape})")

    # Load dataset
    ds_cfg = cfg.datasets[0]
    repo_id = ds_cfg.repo_id
    image_key = ds_cfg.get("image_key", "observation.images.image")
    log.info(f"Loading dataset: {repo_id}")
    ds = LeRobotDataset(repo_id)

    has_gt_reward = "next.reward" in ds.hf_dataset.column_names
    if has_gt_reward:
        log.info("Dataset has 'next.reward' — will plot ground-truth reward alongside.")

    boundaries = get_episode_boundaries(ds)

    # Build encoder
    encoder = build_encoder(cfg, device)

    # Collect reward curves: episode_results[ep_idx] = {reward_key: (steps, vals)}
    episode_results = {}
    for ep_idx in args.episodes:
        if ep_idx >= len(boundaries):
            log.warning(f"Episode {ep_idx} out of range (dataset has {len(boundaries)} episodes), skipping.")
            continue
        ep_start, ep_end = boundaries[ep_idx]
        log.info(f"Evaluating episode {ep_idx}: frames {ep_start}–{ep_end}")
        result = compute_rewards_for_episode(
            encoder, ds, image_key,
            ep_start, ep_end, args.skip,
            goal_emb, baseline_emb, args.alpha, device,
        )
        if has_gt_reward:
            steps = list(range(0, ep_end - ep_start + 1, args.skip))
            gt_vals = [
                float(ds.hf_dataset[ep_start + s]["next.reward"])
                for s in steps
            ]
            result["gt_reward"] = (steps, gt_vals)
        episode_results[ep_idx] = result

    active_specs = []
    if has_gt_reward:
        active_specs.append({"name": "GT Reward", "key": "gt_reward", "ylabel": " "})
    active_specs.extend(REWARD_SPECS)

    valid_episodes = list(episode_results.keys())
    n_cols = len(valid_episodes)
    n_rows = len(active_specs)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4 * n_cols, 3.5 * n_rows),
        squeeze=False,
    )
    # fig.suptitle(f"Reward Curves  (skip={args.skip}, α={args.alpha})", fontsize=13, y=1.01)

    def smooth(vals: list[float], window: int = 5) -> list[float]:
        out = []
        for i in range(len(vals)):
            lo, hi = max(0, i - window // 2), min(len(vals), i + window // 2 + 1)
            out.append(sum(vals[lo:hi]) / (hi - lo))
        return out

    for row, spec in enumerate(active_specs):
        for col, ep_idx in enumerate(valid_episodes):
            ax = axes[row][col]
            steps, vals = episode_results[ep_idx][spec["key"]]
            is_gt = spec["key"] == "gt_reward"
            if is_gt:
                ax.plot(steps, vals, linewidth=1.2, alpha=0.9)
            else:
                ax.plot(steps, vals, alpha=0.25, linewidth=0.8, color="steelblue")
                ax.plot(steps, smooth(vals), linewidth=1.5, color="steelblue")
            ax.set_xlabel("Step (within episode)", fontsize=8)
            ax.set_ylabel(spec["ylabel"], fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
            if row == 0:
                ax.set_title(f"Episode {ep_idx}", fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{spec['name']}\n{spec['ylabel']}", fontsize=8)

    fig.tight_layout()

    # Determine output path
    if args.output is None:
        plot_dir = args.embeddings / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        ep_tag = "_".join(str(e) for e in valid_episodes)
        out_path = plot_dir / f"compare_ep{ep_tag}.png"
    else:
        out_path = args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
