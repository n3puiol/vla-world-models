"""
Single-Stream Diffusion Transformer for VAE latent prediction.

V-JEPA features are used as conditioning context only (not predicted).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# =============================================================================
# Core Building Blocks
# =============================================================================


def _per_token(p: torch.Tensor) -> torch.Tensor:
    """Broadcast a modulation parameter over tokens: [B, D] -> [B, 1, D]; [B, T, D] stays."""
    return p if p.dim() == 3 else p[:, None, :]


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply AdaLN modulation: scale * x + shift (per sequence or per token)"""
    return x * (1.0 + _per_token(scale)) + _per_token(shift)


def get_2d_sincos_pos_embed(
    embed_dim: int,
    grid_size: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Generate 2D sinusoidal positional embeddings."""
    t, n = grid_size

    # Temporal positions
    t_pos = torch.arange(t, device=device).float()
    # Spatial positions
    n_pos = torch.arange(n, device=device).float()

    # Split embedding dim between temporal and spatial
    half_dim = embed_dim // 2

    # Temporal embedding
    t_embed = get_1d_sincos_embed(t_pos, half_dim, device)  # [T, half_dim]
    # Spatial embedding
    n_embed = get_1d_sincos_embed(n_pos, half_dim, device)  # [N, half_dim]

    # Combine: [T, N, embed_dim]
    t_embed = t_embed[:, None, :].expand(t, n, half_dim)
    n_embed = n_embed[None, :, :].expand(t, n, half_dim)

    pos_embed = torch.cat([t_embed, n_embed], dim=-1)
    return pos_embed


def get_1d_sincos_embed(
    positions: torch.Tensor,
    embed_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate 1D sinusoidal positional embeddings."""
    half_dim = embed_dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, device=device) / half_dim)
    args = positions[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar diffusion timesteps into vectors."""

    def __init__(self, hidden_size: int, frequency_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_dim = frequency_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t[:, None]

        half_dim = self.frequency_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, device=t.device) / half_dim)
        args = t * freqs[None, :]
        embed = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(embed)


class AdaLNModulator(nn.Module):
    """Adaptive LayerNorm modulation for attention and MLP."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 6 * hidden_size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, conditioning: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.linear(conditioning)
        return out.chunk(6, dim=-1)


class MLP(nn.Module):
    """Standard MLP with GELU activation."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class CrossAttention(nn.Module):
    """Cross-attention with Flash Attention support."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout_p = dropout

        # Per-head QK normalization: bounds attention logits so they cannot
        # grow without limit over training (prevents late-training entropy
        # collapse / loss explosion)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        b, n, d = q.shape
        _, s, _ = kv.shape

        q = self.q_proj(q).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # Use efficient is_causal path when no mask or bias is provided
        use_causal_flag = is_causal and attn_bias is None and mask is None

        # Build attention mask for SDPA (additive format)
        attn_mask = None
        if not use_causal_flag and (attn_bias is not None or mask is not None or is_causal):
            # Start with bias or zeros
            if attn_bias is not None:
                attn_mask = attn_bias
            else:
                attn_mask = q.new_zeros(b, self.num_heads, n, s)

            # Apply boolean mask (True = attend, False = mask out)
            if mask is not None:
                attn_mask = attn_mask.masked_fill(~mask, float("-inf"))

            # Apply causal pattern if needed (when we have bias but also need causality)
            if is_causal and attn_bias is not None:
                causal_mask = torch.triu(torch.ones(n, s, device=q.device, dtype=torch.bool), diagonal=1)
                attn_mask = attn_mask.masked_fill(causal_mask, float("-inf"))

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=use_causal_flag,
            scale=self.scale,
        )
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.out_proj(out)


class SelfAttention(nn.Module):
    """Self-attention wrapper."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = CrossAttention(hidden_size, num_heads, dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        return self.attn(x, x, mask=mask, attn_bias=attn_bias, is_causal=is_causal)


class TransformerBlock(nn.Module):
    """Standard transformer block for history/context fusion."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = SelfAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = MLP(hidden_size, int(hidden_size * mlp_ratio), hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# =============================================================================
# Single-Stream DiT Block
# =============================================================================


class DiTBlock(nn.Module):
    """
    Single-Stream Diffusion Transformer block.

    Only predicts VAE latents. V-JEPA features are used as additional
    conditioning context via cross-attention.

    Features:
    - Context cross-attention (to image history + state)
    - V-JEPA cross-attention (conditioning from V-JEPA features)
    - Factorized self-attention (spatial or temporal, with action bias)
    - MLP with AdaLN modulation
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        use_action_bias: bool = True,
        use_video_conditioning: bool = True,
        causal_action_conditioning: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_action_bias = use_action_bias
        self.use_video_conditioning = use_video_conditioning
        self.causal_action_conditioning = causal_action_conditioning

        # Layer norms
        self.norm_context = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_attn = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(hidden_size, eps=1e-6)

        # Context cross-attention (to image history + state)
        self.context_attn = CrossAttention(hidden_size, num_heads, dropout)

        # V-JEPA cross-attention (conditioning from V-JEPA features) — optional
        if use_video_conditioning:
            self.norm_vjepa = nn.LayerNorm(hidden_size, eps=1e-6)
            self.vjepa_cross_attn = CrossAttention(hidden_size, num_heads, dropout)
            self.mod_vjepa = AdaLNModulator(hidden_size)

        # Self-attention (single stream)
        self.self_attn = SelfAttention(hidden_size, num_heads, dropout)

        # MLP
        mlp_hidden = int(hidden_size * 4.0)
        self.mlp = MLP(hidden_size, mlp_hidden, hidden_size, dropout)

        # AdaLN modulators (single set for VAE stream only)
        self.mod_context = AdaLNModulator(hidden_size)
        self.mod_attn = AdaLNModulator(hidden_size)

        # Action bias projection for temporal attention
        if use_action_bias:
            self.action_to_bias = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, num_heads),
            )
            nn.init.zeros_(self.action_to_bias[-1].weight)
            nn.init.zeros_(self.action_to_bias[-1].bias)

    def _get_conditioning(
        self,
        t_embedding: torch.Tensor,
        actions: torch.Tensor,
        block_type: str,
        b: int,
        t: int,
        c: int,
        n: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare conditioning tensors."""
        if block_type == "spatial":
            cond = t_embedding.repeat_interleave(t, dim=0)
            cond = cond + actions.reshape(b * t, n)
            actions_seq = None
        else:
            cond = t_embedding.repeat_interleave(c, dim=0)
            actions_seq = actions[:, None, :, :].expand(b, c, t, n).reshape(b * c, t, n)
            if self.causal_action_conditioning:
                # Per-frame conditioning: frame k sees the running mean of
                # actions 0..k only ([B*C, T, N]); with the shifted layout
                # (actions at 0..12, frames at 3..15) action k precedes frame k
                counts = torch.arange(1, t + 1, device=actions.device, dtype=actions_seq.dtype)
                cond = cond[:, None, :] + actions_seq.cumsum(dim=1) / counts[None, :, None]
            else:
                # Legacy: every frame sees the mean over all actions (non-causal)
                cond = cond + actions_seq.mean(dim=1)
        return cond, actions_seq

    def _compute_action_attention_bias(
        self,
        actions_seq: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """Compute attention bias from per-timestep actions for temporal attention."""
        action_bias = self.action_to_bias(actions_seq)
        bias = action_bias.permute(0, 2, 1).unsqueeze(2)
        return bias.expand(-1, -1, seq_len, -1)

    def _reshape_for_attention(
        self,
        x: torch.Tensor,
        block_type: str,
    ) -> tuple[torch.Tensor, tuple]:
        b, t, c, n = x.shape
        if block_type == "spatial":
            x = x.reshape(b * t, c, n)
            shape_info = (b, t, c, n, "spatial")
        else:
            x = x.permute(0, 2, 1, 3).reshape(b * c, t, n)
            shape_info = (b, t, c, n, "temporal")
        return x, shape_info

    def _restore_shape(
        self,
        x: torch.Tensor,
        shape_info: tuple,
    ) -> torch.Tensor:
        b, t, c, n, block_type = shape_info
        if block_type == "spatial":
            x = x.reshape(b, t, c, n)
        else:
            x = x.reshape(b, c, t, n).permute(0, 2, 1, 3)
        return x

    def forward(
        self,
        x: torch.Tensor,
        t_embedding: torch.Tensor,
        image_context: torch.Tensor,
        vjepa_context: torch.Tensor,
        block_type: str,
        state: torch.Tensor = None,
        actions: torch.Tensor = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for single-stream DiTBlock.

        Args:
            x: VAE latents [B, T, C, N] (C=spatial patches, N=hidden_size)
            t_embedding: Timestep embedding [B, hidden_size]
            image_context: Image history context [B, T_hist*N, hidden_size]
            vjepa_context: V-JEPA context for conditioning [B, T_hist*N, hidden_size]
            block_type: "spatial" or "temporal"
            state: State tokens [B, S, hidden_size]
            actions: Action tokens [B, T, hidden_size]
            context_mask: Optional attention mask

        Returns:
            x: Updated VAE latents [B, T, C, N]
        """
        assert block_type in ["spatial", "temporal"]

        b, t, c, n = x.shape

        # Build full context (state + image history)
        context = torch.cat([state, image_context], dim=1)

        # 1. Context cross-attention (modulated)
        s_ctx, sc_ctx, g_ctx, _, _, _ = self.mod_context(t_embedding)
        x_flat = x.reshape(b, t * c, n)
        x_normed = self.norm_context(x_flat)
        x_normed = x_normed * (1.0 + sc_ctx[:, None, :]) + s_ctx[:, None, :]
        y_ctx = self.context_attn(x_normed, context, mask=context_mask)
        x_flat = x_flat + (1.0 + g_ctx[:, None, :]) * y_ctx
        x = x_flat.reshape(b, t, c, n)

        # 2. V-JEPA cross-attention (modulated conditioning) — skipped when disabled
        if self.use_video_conditioning:
            s_vj, sc_vj, g_vj, _, _, _ = self.mod_vjepa(t_embedding)
            x_flat = x.reshape(b, t * c, n)
            x_normed = self.norm_vjepa(x_flat)
            x_normed = x_normed * (1.0 + sc_vj[:, None, :]) + s_vj[:, None, :]
            y_vjepa = self.vjepa_cross_attn(x_normed, vjepa_context)
            x_flat = x_flat + (1.0 + g_vj[:, None, :]) * y_vjepa
            x = x_flat.reshape(b, t, c, n)

        # 3. Prepare conditioning for self-attention
        cond, actions_seq = self._get_conditioning(t_embedding, actions, block_type, b, t, c, n)

        # 4. Compute action attention bias for temporal blocks
        attn_bias = None
        if block_type == "temporal" and self.use_action_bias:
            attn_bias = self._compute_action_attention_bias(actions_seq, t)

        # 5. Reshape for factorized attention
        x, shape_info = self._reshape_for_attention(x, block_type)

        # 6. Self-attention with AdaLN modulation (use is_causal for temporal attention)
        is_causal = block_type == "temporal"
        s_attn, sc_attn, g_attn, s_mlp, sc_mlp, g_mlp = self.mod_attn(cond)
        x_normed = modulate(self.norm_attn(x), s_attn, sc_attn)
        y_attn = self.self_attn(x_normed, attn_bias=attn_bias, is_causal=is_causal)
        x = x + (1.0 + _per_token(g_attn)) * y_attn

        # 8. MLP with AdaLN modulation
        x = x + (1.0 + _per_token(g_mlp)) * self.mlp(modulate(self.norm_mlp(x), s_mlp, sc_mlp))

        # 9. Restore shape
        x = self._restore_shape(x, shape_info)

        return x


# =============================================================================
# Single-Stream Diffusion Transformer
# =============================================================================


class DiffusionTransformer(nn.Module):
    """
    Single-Stream Diffusion Transformer for VAE latent prediction.

    Only predicts VAE latents. V-JEPA features are used as conditioning
    context only (via cross-attention in each DiTBlock).

    Args:
        image_channels: Number of channels in image latents (SD-VAE typically 4)
        vjepa_channels: Number of channels in V-JEPA features (e.g., 1024)
        hidden_size: Hidden dimension for transformer
        num_heads: Number of attention heads
        n_layers: Number of transformer blocks
        dropout: Dropout rate
        use_action_bias: Use action bias in temporal attention
        history_fusion_layers: Number of layers for history fusion
    """

    def __init__(
        self,
        image_channels: int,
        vjepa_channels: int,
        hidden_size: int,
        num_heads: int,
        n_layers: int,
        dropout: float = 0.0,
        use_action_bias: bool = True,
        history_fusion_layers: int = 2,
        num_secondary_views: int = 0,
        use_video_conditioning: bool = True,
        causal_action_conditioning: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.num_secondary_views = num_secondary_views
        self.use_video_conditioning = use_video_conditioning
        # Activation checkpointing while training (runtime switch, not saved);
        # turning it off trades memory for speed at small batch sizes
        self.grad_checkpointing = True

        # Timestep embedding
        self.time_encoder = TimestepEmbedder(hidden_size)

        # Input projection for VAE latents
        self.image_encoder = nn.Linear(image_channels, hidden_size)

        # V-JEPA encoder and context fusion (optional)
        if use_video_conditioning:
            self.vjepa_encoder = nn.Linear(vjepa_channels, hidden_size)
            self.vjepa_context_fusion = nn.ModuleList(
                [TransformerBlock(hidden_size, num_heads, mlp_ratio=2.0) for _ in range(history_fusion_layers)]
            )

        # Joint context fusion (primary + secondary views fused together)
        self.context_fusion = nn.ModuleList(
            [TransformerBlock(hidden_size, num_heads, mlp_ratio=2.0) for _ in range(history_fusion_layers)]
        )

        # Learned view identity embedding: index 0=primary, 1..V=secondary cameras
        if num_secondary_views > 0:
            self.view_embedding = nn.Embedding(1 + num_secondary_views, hidden_size)
            nn.init.zeros_(self.view_embedding.weight)

        # DiT blocks with alternating spatial/temporal attention
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_action_bias=use_action_bias,
                    use_video_conditioning=use_video_conditioning,
                    causal_action_conditioning=causal_action_conditioning,
                )
                for _ in range(n_layers)
            ]
        )

        # Output projection (zero-initialized for stable training)
        self.final_norm = nn.LayerNorm(hidden_size)
        self.final_linear = nn.Linear(hidden_size, image_channels)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def _ckpt(self) -> bool:
        return self.training and getattr(self, "grad_checkpointing", True)

    def encode_context(
        self,
        image_history: torch.Tensor,
        secondary_histories: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        """Jointly encode primary and secondary view tokens with view identity embeddings.

        Primary history and secondary current-frame tokens are concatenated before
        the fusion transformer, enabling cross-view self-attention during encoding.

        Args:
            image_history: Primary VAE latents [B, T_hist, N, C_img]
            secondary_histories: List of [B, T_sec, N, C_img] secondary view latents, or None

        Returns:
            context: [B, T_hist*N + sum(T_sec_i*N), hidden_size]
        """
        b, t_hist, n, _ = image_history.shape
        primary_flat = self.image_encoder(image_history).reshape(b, t_hist * n, -1)
        # [B, T_hist*N, hidden_size]

        # 2D sin-cos pos embed (temporal + spatial) so fusion self-attn and
        # downstream cross-attn can use positional alignment, not just content.
        primary_pos = get_2d_sincos_pos_embed(
            self.hidden_size, (t_hist, n), image_history.device
        ).reshape(t_hist * n, -1)
        primary_flat = primary_flat + primary_pos

        has_secondary = (
            secondary_histories
            and self.num_secondary_views > 0
            and hasattr(self, "view_embedding")
        )

        if not has_secondary:
            x = primary_flat
            for blk in self.context_fusion:
                x = checkpoint(blk, x, use_reentrant=False) if self._ckpt() else blk(x)
            return x  # [B, T_hist*N, hidden_size]

        # Tag primary tokens with view index 0
        v0 = torch.zeros(1, dtype=torch.long, device=image_history.device)
        primary_flat = primary_flat + self.view_embedding(v0)  # broadcasts over [B, T_hist*N]

        all_seqs = [primary_flat]
        for i, hist in enumerate(secondary_histories):
            b_s, t_sec, n_s, _ = hist.shape
            flat = self.image_encoder(hist).reshape(b_s, t_sec * n_s, -1)
            sec_pos = get_2d_sincos_pos_embed(
                self.hidden_size, (t_sec, n_s), hist.device
            ).reshape(t_sec * n_s, -1)
            flat = flat + sec_pos
            vi = torch.tensor([i + 1], dtype=torch.long, device=hist.device)
            flat = flat + self.view_embedding(vi)  # broadcasts over [B, T_sec*N]
            all_seqs.append(flat)

        # Concatenate all views then run joint cross-view fusion
        x = torch.cat(all_seqs, dim=1)  # [B, T_hist*N + sum(T_sec_i*N), hidden_size]
        for blk in self.context_fusion:
            x = checkpoint(blk, x, use_reentrant=False) if self._ckpt() else blk(x)
        return x

    def encode_vjepa_context(self, video_history: torch.Tensor | None) -> torch.Tensor | None:
        """Encode V-JEPA history as conditioning context."""
        if not self.use_video_conditioning or video_history is None:
            return None
        b, t, n, _ = video_history.shape
        vjepa_hist = self.vjepa_encoder(video_history)

        # Flatten and fuse
        vjepa_flat = vjepa_hist.reshape(b, t * n, -1)

        # 2D sin-cos pos embed (temporal + spatial) — see encode_context.
        vjepa_pos = get_2d_sincos_pos_embed(
            self.hidden_size, (t, n), video_history.device
        ).reshape(t * n, -1)
        vjepa_flat = vjepa_flat + vjepa_pos

        for fusion_block in self.vjepa_context_fusion:
            if self._ckpt():
                vjepa_flat = checkpoint(fusion_block, vjepa_flat, use_reentrant=False)
            else:
                vjepa_flat = fusion_block(vjepa_flat)

        return vjepa_flat

    def forward(
        self,
        x_image_noisy: torch.Tensor,
        image_history: torch.Tensor,
        video_history: torch.Tensor,
        timestep: torch.Tensor,
        action_tokens: torch.Tensor = None,
        state_tokens: torch.Tensor = None,
        secondary_image_histories: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x_image_noisy: Noisy VAE latents [B, T, N, C_img]
            image_history: History VAE latents [B, T_hist, N, C_img]
            video_history: History V-JEPA features [B, T_hist, N, C_vid] (conditioning only)
            timestep: Diffusion timestep [B]
            action_tokens: Action conditioning [B, T, hidden_size]
            state_tokens: State conditioning [B, S, hidden_size]
            secondary_image_histories: Optional list of [B, T_hist, N, C_img] secondary view VAE latents

        Returns:
            pred_velocity: Predicted velocity for VAE latents [B, T, N, C_img]
        """
        # Encode noisy input
        x = self.image_encoder(x_image_noisy)

        # Add positional embeddings
        b, t, n, _ = x.shape
        pos = get_2d_sincos_pos_embed(self.hidden_size, (t, n), x.device)
        x = x + pos

        # Encode timestep
        t_embedding = self.time_encoder(torch.log(timestep + 1e-8))

        # Add 1D temporal pos embed to action tokens so AdaLN conditioning and
        # the temporal action bias can distinguish per-timestep ordering.
        if action_tokens is not None:
            t_act = action_tokens.shape[1]
            action_pos = get_1d_sincos_embed(
                torch.arange(t_act, device=action_tokens.device).float(),
                self.hidden_size,
                action_tokens.device,
            )
            action_tokens = action_tokens + action_pos[None, :, :]

        # Encode history contexts (joint cross-view fusion when secondary views present)
        image_context = self.encode_context(image_history, secondary_image_histories)
        vjepa_context = self.encode_vjepa_context(video_history)

        # Process through DiT blocks
        for i, block in enumerate(self.blocks):
            block_type = "spatial" if i % 2 == 0 else "temporal"

            if self._ckpt():
                x = checkpoint(
                    self._block_forward,
                    block,
                    x,
                    t_embedding,
                    image_context,
                    vjepa_context,
                    state_tokens,
                    action_tokens,
                    block_type,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x=x,
                    t_embedding=t_embedding,
                    image_context=image_context,
                    vjepa_context=vjepa_context,
                    state=state_tokens,
                    actions=action_tokens,
                    block_type=block_type,
                )

        # Output projection
        x = self.final_norm(x)
        x = self.final_linear(x)

        return x

    @staticmethod
    def _block_forward(
        block: DiTBlock,
        x: torch.Tensor,
        t_embedding: torch.Tensor,
        image_context: torch.Tensor,
        vjepa_context: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        block_type: str,
    ) -> torch.Tensor:
        """Static method for checkpointing."""
        return block(
            x=x,
            t_embedding=t_embedding,
            image_context=image_context,
            vjepa_context=vjepa_context,
            state=state,
            actions=actions,
            block_type=block_type,
        )
