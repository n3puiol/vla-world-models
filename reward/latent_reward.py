"""
Batched, differentiable goal-embedding reward on VAE latents.

Vectorized port of reward/goal_embedding.py:compute_regularized_reward with
the affine calibration from embeddings/<dataset>/calibration.json, so dreamed
latents from Predictor.dream() can be scored (and ascended) directly without
decoding to images.
"""

import json
from pathlib import Path

import torch


class LatentReward:
    """Calibrated goal-baseline regularized reward over batches of latents."""

    def __init__(self, embeddings_dir: str | Path, device: torch.device):
        embeddings_dir = Path(embeddings_dir)
        self.device = device
        self.goal = torch.load(
            embeddings_dir / "goal_embedding.pt", map_location=device, weights_only=True
        ).float()
        self.baseline = torch.load(
            embeddings_dir / "baseline_embedding.pt", map_location=device, weights_only=True
        ).float()

        calib_path = embeddings_dir / "calibration.json"
        with open(calib_path) as f:
            calib = json.load(f)
        self.alpha = float(calib["alpha"])
        self.a = float(calib["a"])
        self.b = float(calib["b"])
        self.est_min = float(calib["est_min"])
        self.est_max = float(calib["est_max"])

        # Precompute projection direction (Definition 1, VLM-RMs)
        self._direction = self.goal - self.baseline
        self._direction_norm_sq = (self._direction ** 2).sum().clamp(min=1e-6)

    def raw(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw regularized reward.

        Args:
            latents: [..., N, C] VAE latents (N spatial patches); the
                state embedding is the spatial mean, matching
                goal_embedding.py:encode_frame.

        Returns:
            rewards: [...] (input shape minus the last two dims)
        """
        s = latents.float().mean(dim=-2)  # [..., C]
        g, b = self.goal, self.baseline
        projection_scalar = ((s - b) * self._direction).sum(-1) / self._direction_norm_sq
        projected_s = b + projection_scalar.unsqueeze(-1) * self._direction
        blended = (1 - self.alpha) * s + self.alpha * projected_s
        return 1.0 - 0.5 * ((blended - g) ** 2).sum(-1)

    def calibrated(self, latents: torch.Tensor) -> torch.Tensor:
        """Calibrated reward: affine map of min-max normalized raw reward."""
        r_norm = (self.raw(latents) - self.est_min) / (self.est_max - self.est_min)
        return self.a * r_norm + self.b

    def calibrate_raw(self, raw: torch.Tensor) -> torch.Tensor:
        r_norm = (raw - self.est_min) / (self.est_max - self.est_min)
        return self.a * r_norm + self.b

    @torch.no_grad()
    def frame_reward(self, encoder, frames: torch.Tensor) -> torch.Tensor:
        """Calibrated reward of real frames.

        Args:
            encoder: VAEEncoder
            frames: [B, T, H, W, C] in [-1, 1]

        Returns:
            rewards: [B, T]
        """
        latents = encoder(frames)  # [B, T, N, C]
        return self.calibrated(latents)
