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
from models.tokenizer import ScalarTokenizer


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

        self._horizon = config.horizon
        self._horizon_skip = config.horizon_skip
        self._num_denoise_steps = config.num_denoise_steps

        # Encoders
        self._image_encoder = ImageEncoder(config).to(config.device)
        self._video_encoder = VideoEncoder(config).to(config.device)

        # Action and state embedders
        if config.use_scalar_tokenizer:
            self._action_tokenizer = ScalarTokenizer(
                hidden_size=config.hidden_size,
                max_dim=config.max_action_dim,
            ).to(config.device)
            self._state_tokenizer = ScalarTokenizer(
                hidden_size=config.hidden_size,
                max_dim=config.max_state_dim,
            ).to(config.device)
        else:
            self._action_embedder = nn.Linear(config.action_dim, config.hidden_size).to(config.device)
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

    def _embed_actions(
        self,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed actions into [B, T, hidden_size].

        With scalar tokenizer: tokenize per-dim, then masked mean pool.
        Without: single linear projection.
        """
        if self.config.use_scalar_tokenizer:
            # [B, T, D] -> [B, T, D, hidden_size]
            tokens, _ = self._action_tokenizer(actions, action_mask)
            # Masked mean pool across D -> [B, T, hidden_size]
            if action_mask is not None:
                mask_f = action_mask.unsqueeze(-1).float()  # [B, T, D, 1]
                return (tokens * mask_f).sum(dim=2) / mask_f.sum(dim=2).clamp(min=1)
            return tokens.mean(dim=2)
        return self._action_embedder(actions)

    def _embed_state(
        self,
        state: torch.Tensor,
        state_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Embed state into context tokens.

        With scalar tokenizer: [B, S] -> [B, S, hidden_size] (one token per dim).
        Without: [B, S] -> [B, 1, hidden_size] (single token).

        Returns (state_features, state_context_mask) where state_context_mask
        is a bool tensor [B, S] for masking padded state dims in cross-attention,
        or None when no masking is needed.
        """
        if self.config.use_scalar_tokenizer:
            # [B, S] -> [B, S, hidden_size]
            tokens, _ = self._state_tokenizer(state, state_mask)
            return tokens, state_mask
        return self._state_embedder(state).unsqueeze(1), None

    def embed_inputs(
            self,
            observation: Dict[str, torch.Tensor],
            h: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed observation images into VAE and V-JEPA features."""
        images = observation[self._primary_image_key]  # [B, T, H, W, C]

        image_features = self._image_encoder(images)
        video_features = self._video_encoder(images[:, :h])

        return image_features, video_features

    def _build_context_mask(
        self,
        state_context_mask: torch.Tensor | None,
        image_context_len: int,
        device: torch.device,
        batch_size: int,
    ) -> torch.Tensor | None:
        """Build cross-attention context mask combining state and image context.

        Returns [B, 1, 1, S + image_context_len] broadcastable mask, or None.
        """
        if state_context_mask is None:
            return None
        # state_context_mask: [B, S]
        image_mask = torch.ones(batch_size, image_context_len, dtype=torch.bool, device=device)
        # [B, S + image_context_len] -> [B, 1, 1, S + image_context_len]
        return torch.cat([state_context_mask, image_mask], dim=1).unsqueeze(1).unsqueeze(1)

    def compute_loss(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor = None,
            state: torch.Tensor = None,
            action_mask: torch.Tensor = None,
            state_mask: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss for VAE latent prediction.

        V-JEPA features are used as conditioning context only.

        Args:
            observation: Dict mapping view names to images [B, T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            action_mask: Bool mask [B, T, action_dim], True=real
            state_mask: Bool mask [B, state_dim], True=real

        Returns:
            Dict with 'loss' value
        """
        b = observation[self._primary_image_key].shape[0]

        h = self._horizon // self._horizon_skip

        image_features, video_features = self.embed_inputs(observation, h)

        # Split into history and future
        image_history = image_features[:, : h]
        video_history = video_features
        image_future = image_features[:, h: h * 2]

        # Action features
        action_features = None
        if actions is not None:
            action_features = self._embed_actions(actions, action_mask)

        # State features
        state_features, state_context_mask = None, None
        if state is not None:
            state_features, state_context_mask = self._embed_state(state, state_mask)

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

    @torch.inference_mode()
    def predict_future(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor | None = None,
            state: torch.Tensor | None = None,
            action_mask: torch.Tensor | None = None,
            state_mask: torch.Tensor | None = None,
            decode_to_images: bool = False,
            denoise_steps: int | None = None,
    ) -> torch.Tensor:
        """Predict future VAE latents using flow matching inference.

        Args:
            observation: Dict mapping view names to images [B, T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            action_mask: Bool mask [B, T, action_dim], True=real
            state_mask: Bool mask [B, state_dim], True=real
            decode_to_images: Whether to decode latents to images
            denoise_steps: Number of denoising steps to use (defaults to model setting)

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = observation[self._primary_image_key].shape[0]
        h = self._horizon // self._horizon_skip

        image_features, video_features = self.embed_inputs(observation, h)

        image_history = image_features[:, : h]
        video_history = video_features

        # Action features
        action_features = None
        if actions is not None:
            action_features = self._embed_actions(actions, action_mask)

        # State features
        state_features = None
        if state is not None:
            state_features, _ = self._embed_state(state, state_mask)

        # Initialize with noise (shape matches image latents for prediction horizon)
        _, _, n, c = image_features.shape
        x_t = torch.randn(b, h, n, c, device=image_features.device, dtype=image_features.dtype)

        num_steps = denoise_steps if denoise_steps is not None else self._num_denoise_steps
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
