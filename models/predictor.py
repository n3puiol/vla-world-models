"""
Single-Stream Predictor for VAE latent prediction.

V-JEPA features are used as conditioning context only (not predicted).
"""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import DiffusionTransformer, VAEEncoder, CNNEncoder, PredictorConfig, VJEPA2Encoder, DINOv3Encoder, SmolVLAEncoder, XVLAEncoder, PI05Encoder
from models.tokenizer import ScalarTokenizer


class Predictor(nn.Module):
    """
    Single-stream video predictor.

    Predicts future VAE latents using V-JEPA features as conditioning context.
    """

    # Flow-matching timestep range. Shared between training (sampling) and
    # inference (model-input clamping) so the model is never queried OOD at
    # t=0 or t=1.
    _TIMESTEP_MIN = 0.02
    _TIMESTEP_MAX = 0.98

    def __init__(self, config: PredictorConfig):
        super().__init__()
        self.config = config
        self._primary_image_key = config.primary_image_key
        self._ignore_image_keys = config.ignore_image_keys
        self._secondary_image_keys = config.secondary_image_keys

        self._horizon = config.horizon
        self._horizon_skip = config.horizon_skip
        self._num_denoise_steps = config.num_denoise_steps
        self._use_video_conditioning = config.use_video_conditioning

        # Image encoder (VAE, SmolVLA, or XVLA)
        if config.encoder_type == "smolvla":
            self._image_encoder = SmolVLAEncoder(config)
            image_channels = self._image_encoder.output_channels
        elif config.encoder_type == "xvla":
            self._image_encoder = XVLAEncoder(config)
            image_channels = self._image_encoder.output_channels
        elif config.encoder_type == "pi05":
            self._image_encoder = PI05Encoder(config)
            image_channels = self._image_encoder.output_channels
        elif config.encoder_type == "cnn":
            self._image_encoder = CNNEncoder(config)
            image_channels = config.image_channels
        else:
            self._image_encoder = VAEEncoder(config)
            image_channels = config.image_channels

        # Trainable encoder is optimized via reconstruction loss only; its
        # latents are detached before being used as flow-matching targets.
        self._train_image_encoder = config.encoder_type == "cnn"
        self._recon_loss_weight = config.recon_loss_weight

        # Video encoder for conditioning (optional)
        if self._use_video_conditioning:
            if config.video_encoder_type == "dinov3":
                self._video_encoder = DINOv3Encoder(config)
            else:
                self._video_encoder = VJEPA2Encoder(config)

        # Action and state embedders
        self._action_tokenizer = ScalarTokenizer(
            hidden_size=config.hidden_size,
            max_dim=config.max_action_dim,
            dim_aware=config.dim_aware_tokens,
        )
        self._state_tokenizer = ScalarTokenizer(
            hidden_size=config.hidden_size,
            max_dim=config.max_state_dim,
            dim_aware=config.dim_aware_tokens,
        )

        # Learned null tokens for missing modalities (zero-init = no-op at start)
        self._null_action = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self._null_state = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        # Single-stream diffusion transformer
        self._diffusion_transformer = DiffusionTransformer(
            image_channels=image_channels,
            vjepa_channels=config.video_channels,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            n_layers=config.num_layers,
            num_secondary_views=len(config.secondary_image_keys),
            use_video_conditioning=config.use_video_conditioning,
            causal_action_conditioning=config.causal_action_conditioning,
        )

    def _embed_actions(
        self,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed actions into [B, T, hidden_size].

        tokenize per-dim, then masked mean pool.
        """
        # [B, T, D] -> [B, T, D, hidden_size]
        tokens, _ = self._action_tokenizer(actions, action_mask)
        # Masked mean pool across D -> [B, T, hidden_size]
        if action_mask is not None:
            mask_f = action_mask.unsqueeze(-1).float()  # [B, T, D, 1]
            return (tokens * mask_f).sum(dim=2) / mask_f.sum(dim=2).clamp(min=1)
        return tokens.mean(dim=2)

    def _embed_state(
        self,
        state: torch.Tensor,
        state_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed state into a single context token.

        Tokenizes per-dimension, then masked mean pools to [B, 1, hidden_size].
        """
        # [B, S] -> [B, S, hidden_size]
        tokens, _ = self._state_tokenizer(state, state_mask)
        # Masked mean pool across S -> [B, 1, hidden_size]
        if state_mask is not None:
            mask_f = state_mask.unsqueeze(-1).float()  # [B, S, 1]
            return (tokens * mask_f).sum(dim=1, keepdim=True) / mask_f.sum(
                dim=1, keepdim=True
            ).clamp(min=1)
        return tokens.mean(dim=1, keepdim=True)

    def embed_observations(
        self,
        observation: Dict[str, torch.Tensor],
        h: int,
        secondary_images: Dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        """Embed observation images into VAE and V-JEPA features.

        Returns:
            image_features: Primary VAE latents [B, T, N, C_img]
            video_features: Primary V-JEPA features [B, T_hist, N, C_vid]
            secondary_features: List of secondary VAE latents [B, T_hist, N, C_img], or None
        """
        images = observation[self._primary_image_key]  # [B, T, H, W, C]

        image_features = self._image_encoder(images)
        if self._use_video_conditioning:
            video_features = self._video_encoder(images[:, :h])
        else:
            video_features = None

        # Encode secondary views (VAE only, history only)
        secondary_features = None
        if secondary_images and self._secondary_image_keys:
            sec_list = []
            for sec_key in self._secondary_image_keys:
                if sec_key in secondary_images:
                    sec_list.append(self._image_encoder(secondary_images[sec_key]))
            if sec_list:
                secondary_features = sec_list

        return image_features, video_features, secondary_features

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
        image_mask = torch.ones(
            batch_size, image_context_len, dtype=torch.bool, device=device
        )
        # [B, S + image_context_len] -> [B, 1, 1, S + image_context_len]
        return (
            torch.cat([state_context_mask, image_mask], dim=1).unsqueeze(1).unsqueeze(1)
        )

    def forward(
        self,
        observation: Dict[str, torch.Tensor],
        actions: torch.Tensor = None,
        state: torch.Tensor = None,
        action_mask: torch.Tensor = None,
        state_mask: torch.Tensor = None,
        secondary_images: Dict[str, torch.Tensor] | None = None,
        future_is_pad: torch.Tensor | None = None,
        noise_generator: torch.Generator | None = None,
        timestep: torch.Tensor | None = None,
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
            secondary_images: Optional dict of secondary camera views {key: [B, T_hist, H, W, C]}
            future_is_pad: Optional bool [B, h], True = padded future frame; the
                flow loss is averaged over real frames only (review 1.12)
            noise_generator: Optional generator for the flow-matching noise
                (fixed-noise validation loss)
            timestep: Optional fixed flow-matching timesteps [B]

        Returns:
            Dict with 'loss' value
        """
        b = observation[self._primary_image_key].shape[0]

        h = self._horizon // self._horizon_skip

        image_features, video_features, secondary_features = self.embed_observations(
            observation,
            h,
            secondary_images=secondary_images,
        )

        # Trainable encoder: reconstruction loss with gradients, then detach so
        # the flow-matching loss cannot collapse the latent space.
        recon_loss = None
        if self._train_image_encoder:
            recon = self._image_encoder.decode(image_features)
            recon_loss = F.mse_loss(recon, observation[self._primary_image_key])
            image_features = image_features.detach()
            if secondary_features is not None:
                secondary_features = [f.detach() for f in secondary_features]

        # Split into history and future
        image_history = image_features[:, :h]
        video_history = video_features
        image_future = image_features[:, h : h * 2]

        # Action features (null token when absent)
        if actions is not None:
            action_features = self._embed_actions(actions, action_mask)
        else:
            action_features = self._null_action.expand(b, h, -1)

        # State features (null token when absent)
        if state is not None:
            state_features = self._embed_state(state, state_mask)
        else:
            state_features = self._null_state.expand(b, 1, -1)

        # Flow matching training
        if noise_generator is None:
            image_noise = torch.randn_like(image_future)
        else:
            image_noise = torch.randn(
                image_future.shape, generator=noise_generator,
                device=image_future.device, dtype=image_future.dtype,
            )
        t_min, t_max = self._TIMESTEP_MIN, self._TIMESTEP_MAX
        if timestep is None:
            timestep = torch.rand(b, device=image_future.device) * (t_max - t_min) + t_min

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
            secondary_image_histories=secondary_features,
        )

        if future_is_pad is None:
            flow_loss = F.mse_loss(v_image_pred, target_velocity_image)
        else:
            per_frame = (v_image_pred.float() - target_velocity_image.float()).pow(2).mean(dim=(2, 3))
            real = (~future_is_pad.bool()).to(per_frame.dtype)  # [B, h]
            flow_loss = (per_frame * real).sum() / real.sum().clamp(min=1.0)
        if recon_loss is not None:
            return {
                "loss": flow_loss + self._recon_loss_weight * recon_loss,
                "flow_loss": flow_loss,
                "recon_loss": recon_loss,
            }
        return {
            "loss": flow_loss,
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
        secondary_images: Dict[str, torch.Tensor] | None = None,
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
            secondary_images: Optional dict of secondary camera views {key: [B, T_hist, H, W, C]}

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = observation[self._primary_image_key].shape[0]
        h = self._horizon // self._horizon_skip

        image_features, video_features, secondary_features = self.embed_observations(
            observation,
            h,
            secondary_images=secondary_images,
        )

        image_history = image_features[:, :h]
        video_history = video_features

        # Action features (null token when absent)
        if actions is not None:
            action_features = self._embed_actions(actions, action_mask)
        else:
            action_features = self._null_action.expand(b, h, -1)

        # State features (null token when absent)
        if state is not None:
            state_features = self._embed_state(state, state_mask)
        else:
            state_features = self._null_state.expand(b, 1, -1)

        # Initialize with noise (shape matches image latents for prediction horizon)
        _, _, n, c = image_features.shape
        x_t = torch.randn(
            b, h, n, c, device=image_features.device, dtype=image_features.dtype
        )

        num_steps = (
            denoise_steps if denoise_steps is not None else self._num_denoise_steps
        )
        step_size = 1.0 / num_steps
        timesteps = torch.linspace(0.0, 1.0 - step_size, num_steps, device=x_t.device)

        # Clamp timesteps passed to the model to the training range. The
        # integration trajectory still covers [0, 1] via step_size, but the
        # model is never evaluated at t < t_min or t > t_max (OOD).
        t_min, t_max = self._TIMESTEP_MIN, self._TIMESTEP_MAX
        eval_timesteps = timesteps.clamp(t_min, t_max)
        eval_timesteps_next = (timesteps + step_size).clamp(t_min, t_max)

        use_heun = num_steps >= 10

        if use_heun:
            for i in range(num_steps):
                t_batch = eval_timesteps[i].unsqueeze(0).expand(b)
                t_next_batch = eval_timesteps_next[i].unsqueeze(0).expand(b)

                k1 = self._diffusion_transformer(
                    x_image_noisy=x_t,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                    secondary_image_histories=secondary_features,
                )
                x_pred = x_t + k1 * step_size

                k2 = self._diffusion_transformer(
                    x_image_noisy=x_pred,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_next_batch,
                    secondary_image_histories=secondary_features,
                )
                x_t = x_t + (k1 + k2) * (step_size / 2.0)
        else:
            for i in range(num_steps):
                t_batch = eval_timesteps[i].unsqueeze(0).expand(b)
                v_pred = self._diffusion_transformer(
                    x_image_noisy=x_t,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                    secondary_image_histories=secondary_features,
                )
                x_t = x_t + v_pred * step_size

        if decode_to_images:
            if self.config.encoder_type in ("smolvla", "xvla", "pi05"):
                raise ValueError("decode_to_images is not supported in VLM encoder mode (no decoder available)")
            return self._image_encoder.decode(x_t)

        return x_t

    @torch.no_grad()
    def encode_history(self, history_images: torch.Tensor) -> torch.Tensor:
        """Encode history frames into image latents usable in autograd graphs.

        Uses no_grad (not inference_mode) so the resulting latents can be
        consumed by dream() while gradients flow w.r.t. actions.

        Args:
            history_images: [B, T_hist, H, W, C] in [-1, 1]

        Returns:
            latents: [B, T_hist, N, C]
        """
        return self._image_encoder(history_images)

    @torch.no_grad()
    def encode_video_history(self, history_images: torch.Tensor) -> torch.Tensor:
        """Encode history frames into video-conditioning features for dream().

        Computes the same V-JEPA (or DINOv3) features that predict_future and
        training feed to the DiT: the frozen video encoder applied to the
        first h history frames. Compute this once per decision from the real
        frames and pass it to every dream() call; the features do not depend
        on the candidate actions. Uses no_grad (not inference_mode) so the
        result can enter an autograd graph w.r.t. actions.

        Args:
            history_images: [B, T_hist, H, W, C] in [-1, 1]

        Returns:
            video_features: [B, min(T_hist, h), N_vid, C_vid]
        """
        if not self._use_video_conditioning:
            raise ValueError(
                "encode_video_history() needs a video-conditioned checkpoint "
                "(use_video_conditioning=True)"
            )
        h = self._horizon // self._horizon_skip
        return self._video_encoder(history_images[:, :h])

    def dream(
        self,
        image_history_latents: torch.Tensor,
        actions: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        state_mask: torch.Tensor | None = None,
        denoise_steps: int = 5,
        noise: torch.Tensor | None = None,
        use_grad_checkpointing: bool = True,
        video_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable flow-matching rollout (gradients flow into actions).

        Same Euler integration as predict_future, but without inference_mode
        and taking precomputed history latents (from encode_history). Intended
        for action refinement: freeze model params and make `actions` the only
        grad leaf.

        Args:
            image_history_latents: [B, T_hist, N, C] from encode_history
            actions: [B, h, action_dim] normalized to [-1, 1]
            state: [B, state_dim] normalized
            action_mask: Bool [B, h, action_dim], True=real
            state_mask: Bool [B, state_dim], True=real
            denoise_steps: Euler steps (kept small for tractable backprop)
            noise: Optional initial noise [B, h, N, C] for reproducibility
            use_grad_checkpointing: Toggle DiT activation checkpointing
                (gated on .training; dropout is 0.0 so this is numerically
                a no-op apart from memory/compute)
            video_features: Video-conditioning features [B or 1, T_hist, N_vid,
                C_vid] from encode_video_history, computed once from the real
                history frames. Required for video-conditioned checkpoints and
                rejected for VAE-only ones. A batch of 1 is expanded across the
                B candidates.

        Returns:
            Dreamed latents [B, h, N, C]
        """
        b = image_history_latents.shape[0]
        h = self._horizon // self._horizon_skip
        image_history = image_history_latents[:, :h]

        if self._use_video_conditioning:
            if video_features is None:
                raise NotImplementedError(
                    "dream() on a video-conditioned checkpoint needs video_features "
                    "(compute them once with encode_video_history(history_images))"
                )
            if video_features.shape[0] not in (1, b):
                raise ValueError(
                    f"video_features batch {video_features.shape[0]} does not match "
                    f"the {b} candidates (expected 1 or {b})"
                )
            video_history = video_features.expand(b, -1, -1, -1)
        else:
            if video_features is not None:
                raise ValueError(
                    "video_features given, but this checkpoint has "
                    "use_video_conditioning=False"
                )
            video_history = None

        if actions is not None:
            action_features = self._embed_actions(actions, action_mask)
        else:
            action_features = self._null_action.expand(b, h, -1)

        if state is not None:
            state_features = self._embed_state(state, state_mask)
        else:
            state_features = self._null_state.expand(b, 1, -1)

        _, _, n, c = image_history.shape
        if noise is None:
            noise = torch.randn(
                b, h, n, c,
                device=image_history.device,
                dtype=image_history.dtype,
            )
        x_t = noise

        step_size = 1.0 / denoise_steps
        timesteps = torch.linspace(0.0, 1.0 - step_size, denoise_steps, device=x_t.device)
        eval_timesteps = timesteps.clamp(self._TIMESTEP_MIN, self._TIMESTEP_MAX)

        was_training = self._diffusion_transformer.training
        if use_grad_checkpointing and torch.is_grad_enabled():
            self._diffusion_transformer.train(True)
        try:
            for i in range(denoise_steps):
                t_batch = eval_timesteps[i].unsqueeze(0).expand(b)
                v_pred = self._diffusion_transformer(
                    x_image_noisy=x_t,
                    image_history=image_history,
                    video_history=video_history,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_t = x_t + v_pred * step_size
        finally:
            self._diffusion_transformer.train(was_training)

        return x_t

    def get_trainable_parameters(self):
        """Get parameters that should be trained (excluding frozen VAE and VJEPA2)."""
        trainable_params = []
        for _, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
        return trainable_params
