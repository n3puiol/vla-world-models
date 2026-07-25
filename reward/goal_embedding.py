import logging
import sys
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Add project root to sys.path so models/ is importable when run from reward/
sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import torch
from omegaconf import DictConfig

from models import PredictorConfig
from models.encoder import VAEEncoder


def _frame_to_tensor(frame_chw: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert [C, H, W] float32 in [0, 1] to VAEEncoder input [1, 1, H, W, C] in [-1, 1]."""
    x = frame_chw * 2.0 - 1.0        # [0, 1] → [-1, 1]
    x = x.permute(1, 2, 0)           # [C, H, W] → [H, W, C]
    return x.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, H, W, C]


@torch.no_grad()
def encode_frame(encoder: VAEEncoder, frame_chw: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Encode a single [C, H, W] frame → [C_latent] vector (mean over spatial patches)."""
    x = _frame_to_tensor(frame_chw, device)    # [1, 1, H, W, C]
    latent = encoder(x)                         # [1, 1, N, C_latent]
    return latent.squeeze(0).squeeze(0).mean(0) # [C_latent]


def get_episode_boundaries(dataset) -> list[tuple[int, int]]:
    """Return list of (start_idx, end_idx) inclusive frame indices for each episode.

    Derived from the `episode_index` column in the underlying HF dataset.
    """
    import numpy as np

    hf = dataset.hf_dataset
    ep_col = np.array(hf["episode_index"]).flatten()
    # episode_index values are sequential; find where they change
    boundaries = []
    start = 0
    for i in range(1, len(ep_col)):
        if ep_col[i] != ep_col[start]:
            boundaries.append((start, i - 1))
            start = i
    boundaries.append((start, len(ep_col) - 1))
    return boundaries


def compute_goal_embedding(
    encoder: VAEEncoder,
    dataset,
    image_key: str,
    device: torch.device,
) -> torch.Tensor:
    """Mean VAE latent of the last frame of each episode."""
    boundaries = get_episode_boundaries(dataset)
    embeddings = []
    for i, (_, end) in enumerate(boundaries):
        print(f"Computing goal embedding: episode {i + 1}/{len(boundaries)}", end="\r")
        frame = dataset[end][image_key]
        embeddings.append(encode_frame(encoder, frame, device))
    print()
    return torch.stack(embeddings).mean(0)


def compute_baseline_embedding(
    encoder: VAEEncoder,
    dataset,
    image_key: str,
    device: torch.device,
) -> torch.Tensor:
    """Mean VAE latent of the first frame of each episode."""
    boundaries = get_episode_boundaries(dataset)
    embeddings = []
    for i, (start, _) in enumerate(boundaries):
        print(f"Computing baseline embedding: episode {i + 1}/{len(boundaries)}", end="\r")
        frame = dataset[start][image_key]
        embeddings.append(encode_frame(encoder, frame, device))
    print()
    return torch.stack(embeddings).mean(0)


def cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
    return torch.dot(emb1, emb2) / (emb1.norm() * emb2.norm())


def distance_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
    return torch.dist(emb1, emb2)


def compute_regularized_reward(
    state_embedding: torch.Tensor,
    goal_embedding: torch.Tensor,
    baseline_embedding: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """CLIP reward with Goal-Baseline Regularization (Definition 1 from VLM-RMs paper)."""
    s, g, b = state_embedding, goal_embedding, baseline_embedding
    direction = g - b
    direction_norm_sq = (direction ** 2).sum()
    projection_scalar = torch.dot(s - b, direction) / direction_norm_sq.clamp(min=1e-6)
    projected_s = b + projection_scalar * direction
    blended = (1 - alpha) * s + alpha * projected_s
    return 1.0 - 0.5 * ((blended - g) ** 2).sum()


@hydra.main(version_base=None, config_path="../configs", config_name="goal_embedding")
def main(cfg: DictConfig) -> None:
    mode = cfg.mode
    episode = int(cfg.episode)
    skip = int(cfg.skip)
    alpha = float(cfg.alpha)
    output_dir = Path(cfg.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Build PredictorConfig — same construction as scripts/train.py
    model_config = PredictorConfig(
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

    encoder = VAEEncoder(model_config).to(device)
    encoder.eval()

    # Use first dataset in config
    ds_cfg = cfg.datasets[0]
    repo_id = ds_cfg.repo_id
    image_key = ds_cfg.get("image_key", "observation.images.image")

    logging.info(f"Loading dataset: {repo_id}")
    ds = LeRobotDataset(repo_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    goal_path = output_dir / "goal_embedding.pt"
    baseline_path = output_dir / "baseline_embedding.pt"

    if mode == "compute":
        baseline_emb = compute_baseline_embedding(encoder, ds, image_key, device)
        torch.save(baseline_emb, baseline_path)
        logging.info(f"Saved baseline embedding → {baseline_path}")

        goal_emb = compute_goal_embedding(encoder, ds, image_key, device)
        torch.save(goal_emb, goal_path)
        logging.info(f"Saved goal embedding → {goal_path}")

    elif mode == "evaluate":
        goal_emb = torch.load(goal_path, map_location=device, weights_only=True)
        baseline_emb = torch.load(baseline_path, map_location=device, weights_only=True)
        logging.info(f"Loaded embeddings (shape: {goal_emb.shape})")

        boundaries = get_episode_boundaries(ds)

        # episodes can be a single int or a list, e.g. episodes=[0,1,2] or episode=0
        episodes_to_eval = cfg.get("episodes", None)
        if episodes_to_eval is None:
            episodes_to_eval = [episode]
        else:
            episodes_to_eval = list(episodes_to_eval)

        plot_dir = output_dir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4))

        for ep_idx in episodes_to_eval:
            ep_start, ep_end = boundaries[ep_idx]
            logging.info(f"Evaluating episode {ep_idx}: frames {ep_start}–{ep_end}")

            steps, rewards = [], []
            for i in range(ep_start, ep_end + 1, skip):
                frame = ds[i][image_key]
                state_emb = encode_frame(encoder, frame, device)
                reward = compute_regularized_reward(state_emb, goal_emb, baseline_emb, alpha)
                r = reward.item()
                steps.append(i - ep_start)  # relative step within episode
                rewards.append(r)
                print(f"  Episode {ep_idx} step {i - ep_start:3d}: reward={r:.4f}")

            ax.plot(steps, rewards, marker="o", markersize=3, label=f"Episode {ep_idx}")

        ax.set_xlabel("Step (within episode)")
        ax.set_ylabel("Regularized reward")
        ax.set_title(f"Goal-Baseline Regularized Reward  (α={alpha})")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plot_path = plot_dir / f"rewards_ep{'_'.join(str(e) for e in episodes_to_eval)}.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info(f"Saved reward plot → {plot_path}")

    else:
        raise ValueError(f"Unknown mode: {mode!r}. Choose 'compute' or 'evaluate'.")


if __name__ == "__main__":
    main()
