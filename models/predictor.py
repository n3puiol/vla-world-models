from typing import Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import PredictorConfig
from models import DiffusionTransformer
from models import ImageEncoder, VideoEncoder


class Predictor(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        self.config = config
        self._primary_image_key = config.primary_image_key
        self._ignore_image_keys = config.ignore_image_keys

        self._action_horizon = config.action_horizon
        # self._horizon = config.horizon
        # self._history_len = config.history_len
        self._num_denoise_steps = config.num_denoise_steps

        # Encoders
        self._image_encoder = ImageEncoder(config).to(config.device)
        self._video_encoder = VideoEncoder(config).to(config.device)

        # Action embedder
        self._action_embedder = nn.Linear(config.action_dim, config.hidden_size).to(config.device)

        # State embedder - embeds robot proprioception as a conditioning token
        self._state_embedder = nn.Linear(config.state_dim, config.hidden_size).to(config.device)

        # Diffusion transformer operates in fused hidden_size space
        self._diffusion_transformer = DiffusionTransformer(
            image_channels=config.image_channels,
            video_channels=config.video_channels,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            n_layers=config.num_layers,
        ).to(config.device)

    def embed_inputs(
            self, observation: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # primary_images = observation[self._primary_image_key]  # [B*T, H, W, C]
        #
        # t = self._action_horizon
        # b = primary_images.shape[0] // t
        #
        # images = primary_images.reshape(b, t, *primary_images.shape[1:])
        # images = images.permute(0, 1, 4, 2, 3)  # [B, T, C, H, W]
        images = observation[self._primary_image_key].permute(0, 1, 4, 2, 3)

        image_features = self._image_encoder(images)
        video_features = self._video_encoder(images)

        return image_features, video_features

    def compute_loss(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor = None,
            state: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss for video prediction in fused VAE+VJEPA space.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]

        Returns:
            Dict with 'loss' (total), 'vae_loss', and 'vjepa_loss' values
        """
        print("image", observation[self._primary_image_key].shape)
        print("actions", actions.shape)

        # b = observation[self._primary_image_key].shape[0] // self._action_horizon
        b = observation[self._primary_image_key].shape[0]

        image_features, video_features = self.embed_inputs(observation)
        print("image_features", image_features.shape)
        print("video_features", video_features.shape)

        # Split into history and future
        image_history = image_features[:, :self._action_horizon]
        video_history = video_features[:, :self._action_horizon]
        print("image_history", image_history.shape)
        print("video_history", video_history.shape)
        image_future = image_features[:, self._action_horizon:self._action_horizon * 2]
        video_future = video_features[:, self._action_horizon:self._action_horizon * 2]
        print("image_future", image_future.shape)
        print("video_future", video_future.shape)

        # Action features
        action_features = None
        if actions is not None:
            # action_window = actions[:, self._history_len:self._history_len + self._horizon]
            # action_features = self._action_embedder(action_window)
            action_features = self._action_embedder(actions)

        # State features - embed as a single token [B, 1, hidden_size]
        state_features = None
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)

        image_noise = torch.randn_like(image_future)
        video_noise = torch.randn_like(video_future)
        timestep = torch.rand(b, device=image_future.device) * 0.96 + 0.02

        # Flow matching training
        t_expanded = timestep[:, None, None, None]
        x_t_image = (1 - t_expanded) * image_noise + t_expanded * image_future
        x_t_video = (1 - t_expanded) * video_noise + t_expanded * video_future
        target_velocity_image = image_future - image_noise
        target_velocity_video = video_future - video_noise

        # Predict velocity
        v_image_pred, v_video_pred = self._diffusion_transformer(
            x_image_noisy=x_t_image,
            x_video_noisy=x_t_video,
            image_history=image_history,
            video_history=video_history,
            action_tokens=action_features,
            state_tokens=state_features,
            timestep=timestep,
        )

        vae_loss = F.mse_loss(v_image_pred, target_velocity_image)
        vjepa_loss = F.mse_loss(v_video_pred, target_velocity_video)

        total_loss = (
                self.config.vae_loss_weight * vae_loss +
                self.config.vjepa_loss_weight * vjepa_loss
        )

        return {
            "loss": total_loss,
            "vae_loss": vae_loss,
            "vjepa_loss": vjepa_loss,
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
                f"Cannot reshape flattened spatial dim {n} to square. "
                f"Expected perfect square."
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
    ) -> torch.Tensor:
        """Predict future states using flow matching inference in fused space.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            decode_to_images: Whether to decode latents to images

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = observation[self._primary_image_key].shape[0] // self._action_horizon

        image_features, video_features = self.embed_inputs(observation)

        image_history = image_features[:, :self._history_len]
        video_history = video_features[:, :self._history_len]

        # Action features
        action_features = None
        if actions is not None:
            action_window = actions[:, self._history_len:self._history_len + self._horizon]
            action_features = self._action_embedder(action_window)

        # State features - embed as a single token [B, 1, hidden_size]
        state_features = None
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)

        # Initialize with noise in fused space (hidden_size dimension)
        x_t_image = torch.randn_like(image_features[:, self._history_len:self._history_len + self._horizon])
        x_t_video = torch.randn_like(video_features[:, self._history_len:self._history_len + self._horizon])

        num_steps = self._num_denoise_steps
        step_size = 1.0 / num_steps
        timesteps = torch.linspace(0.0, 1.0 - step_size, num_steps, device=x_t_image.device)

        use_heun = num_steps >= 10

        if use_heun:
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t_image.device)
                t_next_batch = torch.full((b,), min(timestep + step_size, 1.0), device=x_t_image.device)

                k1_img, k1_vid = self._diffusion_transformer(
                    x_image_noisy=x_t_image,
                    x_video_noisy=x_t_video,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_img_pred = x_t_image + k1_img * step_size
                x_vid_pred = x_t_video + k1_vid * step_size

                k2_img, k2_vid = self._diffusion_transformer(
                    x_image_noisy=x_img_pred,
                    x_video_noisy=x_vid_pred,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_next_batch,
                )
                x_t_image = x_t_image + (k1_img + k2_img) * (step_size / 2.0)
                x_t_video = x_t_video + (k1_vid + k2_vid) * (step_size / 2.0)
        else:
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t_image.device)
                v_image_pred, v_video_pred = self._diffusion_transformer(
                    x_image_noisy=x_t_image,
                    x_video_noisy=x_t_video,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_t_image = x_t_image + v_image_pred * step_size
                x_t_video = x_t_video + v_video_pred * step_size

        if decode_to_images:
            return self._image_encoder.decode(x_t_image)

        return x_t_image

    def get_trainable_parameters(self):
        """Get parameters that should be trained (excluding frozen VAE and VJEPA2)."""
        trainable_params = []
        for _, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
        return trainable_params
