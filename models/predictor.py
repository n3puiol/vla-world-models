"""
Single-Stream Predictor for VAE latent prediction.

V-JEPA features are used as conditioning context only (not predicted).
"""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import DiffusionTransformer, ImageEncoder, PredictorConfig, VideoEncoder


class Predictor(nn.Module):
    """
    Single-stream video predictor.

    Predicts future VAE latents using V-JEPA features as conditioning context.
    """

    def __init__(self, config: PredictorConfig):
        super().__init__()
        self.config = config
        self._primary_image_key = config.primary_image_key
        self._ignore_image_keys = config.ignore_image_keys

        self._action_horizon = config.action_horizon
        self._num_denoise_steps = config.num_denoise_steps

        # Encoders
        self._image_encoder = ImageEncoder(config).to(config.device)
        self._video_encoder = VideoEncoder(config).to(config.device)

        # Action embedder
        self._action_embedder = nn.Linear(config.action_dim, config.hidden_size).to(config.device)

        # State embedder - embeds robot proprioception as a conditioning token
        self._state_embedder = nn.Linear(config.state_dim, config.hidden_size).to(config.device)

        # Single-stream diffusion transformer (predicts VAE latents only)
        # Note: config.video_channels maps to vjepa_channels in DiffusionTransformer
        self._diffusion_transformer = DiffusionTransformer(
            image_channels=config.image_channels,
            vjepa_channels=config.video_channels,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            n_layers=config.num_layers,
        ).to(config.device)

    def embed_inputs(
            self,
            observation: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed observation images into VAE and V-JEPA features."""
        images = observation[self._primary_image_key]  # [B, T, H, W, C]
        print(f"Input images shape: {images.shape}")

        image_features = self._image_encoder(images)
        print(f"Image features shape: {image_features.shape}")
        video_features = self._video_encoder(images)
        print(f"Video features shape: {video_features.shape}")

        return image_features, video_features

    def compute_loss(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor = None,
            state: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss for VAE latent prediction.

        V-JEPA features are used as conditioning context only.

        Args:
            observation: Dict mapping view names to images [B, T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]

        Returns:
            Dict with 'loss' and 'vae_loss' values
        """
        b = observation[self._primary_image_key].shape[0]

        image_features, video_features = self.embed_inputs(observation)

        # Split into history and future
        image_history = image_features[:, : self._action_horizon]
        video_history = video_features[:, : self._action_horizon]
        image_future = image_features[:, self._action_horizon: self._action_horizon * 2]

        # Action features
        action_features = None
        if actions is not None:
            action_features = self._action_embedder(actions)

        # State features - embed as a single token [B, 1, hidden_size]
        state_features = None
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)

        # Flow matching training
        image_noise = torch.randn_like(image_future)
        timestep = torch.rand(b, device=image_future.device) * 0.96 + 0.02

        t_expanded = timestep[:, None, None, None]
        x_t_image = (1 - t_expanded) * image_noise + t_expanded * image_future
        target_velocity_image = image_future - image_noise

        # Predict VAE velocity (V-JEPA is conditioning only)
        v_image_pred = self._diffusion_transformer(
            x_image_noisy=x_t_image,
            image_history=image_history,
            video_history=video_history,  # Conditioning only
            action_tokens=action_features,
            state_tokens=state_features,
            timestep=timestep,
        )

        return {
            "loss": F.mse_loss(v_image_pred, target_velocity_image),
        }

    def _decode_with_vae(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back to images using the VAE decoder.

        Args:
            latents: [B, T, N, C] where N = H' * W'

        Returns:
            images: [B, T, H, W, C] in range [0, 1]
        """
        b, t, n, c = latents.shape

        h_latent = int(math.sqrt(n))
        w_latent = h_latent
        if h_latent * w_latent != n:
            raise ValueError(
                f"Cannot reshape flattened spatial dim {n} to square. " f"Expected perfect square."
            )

        latents = latents.reshape(b, t, h_latent, w_latent, c)
        latents_flat = latents.reshape(-1, h_latent, w_latent, c)
        latents_flat = latents_flat / self._vae_scaling_factor
        latents_flat = latents_flat.permute(0, 3, 1, 2)

        with torch.no_grad():
            decoded = self._vae.decode(latents_flat).sample

        decoded = decoded.permute(0, 2, 3, 1)
        decoded = decoded.reshape(b, t, *decoded.shape[1:])

        return decoded

    def predict_future(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor | None = None,
            state: torch.Tensor | None = None,
            decode_to_images: bool = False,
            horizon: int | None = None,
    ) -> torch.Tensor:
        """Predict future VAE latents using flow matching inference.

        Args:
            observation: Dict mapping view names to images [B, T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            decode_to_images: Whether to decode latents to images
            horizon: Number of future frames to predict (defaults to action_horizon)

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = observation[self._primary_image_key].shape[0]
        pred_horizon = horizon if horizon is not None else self._action_horizon

        image_features, video_features = self.embed_inputs(observation)

        image_history = image_features[:, : self._action_horizon]
        video_history = video_features[:, : self._action_horizon]

        # Action features
        action_features = None
        if actions is not None:
            action_features = self._action_embedder(actions)

        # State features - embed as a single token [B, 1, hidden_size]
        state_features = None
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)

        # Initialize with noise (shape matches image latents for prediction horizon)
        _, _, n, c = image_features.shape
        x_t = torch.randn(b, pred_horizon, n, c, device=image_features.device, dtype=image_features.dtype)

        num_steps = self._num_denoise_steps
        step_size = 1.0 / num_steps
        timesteps = torch.linspace(0.0, 1.0 - step_size, num_steps, device=x_t.device)

        use_heun = num_steps >= 10

        if use_heun:
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t.device)
                t_next_batch = torch.full((b,), min(timestep + step_size, 1.0), device=x_t.device)

                k1 = self._diffusion_transformer(
                    x_image_noisy=x_t,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_pred = x_t + k1 * step_size

                k2 = self._diffusion_transformer(
                    x_image_noisy=x_pred,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_next_batch,
                )
                x_t = x_t + (k1 + k2) * (step_size / 2.0)
        else:
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t.device)
                v_pred = self._diffusion_transformer(
                    x_image_noisy=x_t,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_t = x_t + v_pred * step_size

        if decode_to_images:
            return self._image_encoder.decode(x_t)

        return x_t

    def get_trainable_parameters(self):
        """Get parameters that should be trained (excluding frozen VAE and VJEPA2)."""
        trainable_params = []
        for _, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
        return trainable_params
