from typing import Tuple, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def sinusoidal_embedding(
        t: torch.Tensor, dim: int, max_period: float = 10_000.0
) -> torch.Tensor:
    """Generate sinusoidal embeddings for timesteps."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t[:, None].float() * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def get_2d_sincos_pos_embed(embed_dim: int, grid: Tuple[int, int], device: torch.device) -> torch.Tensor:
    """Generate 2D sinusoidal positional embeddings."""
    t, n = grid

    def _pe(d: int, pos: torch.Tensor) -> torch.Tensor:
        assert d % 2 == 0
        omega = torch.arange(d // 2, dtype=torch.float32, device=device)
        omega = 1.0 / (10_000 ** (omega / (d / 2)))
        out = torch.einsum("m,d->md", pos.reshape(-1), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=-1)

    d_half = embed_dim // 2
    d_other = embed_dim - d_half
    pos_t = torch.arange(t, dtype=torch.float32, device=device)
    pos_n = torch.arange(n, dtype=torch.float32, device=device)
    emb_t = _pe(d_half, pos_t)  # [t, d/2]
    emb_n = _pe(d_other, pos_n)  # [n, d/2 or d/2+1]
    emb_t = emb_t[:, None, :].repeat(1, n, 1)
    emb_n = emb_n[None, :, :].repeat(t, 1, 1)
    emb = torch.cat([emb_t, emb_n], dim=-1)  # [t, n, C]
    return emb.reshape(1, t * n, embed_dim)


def make_block_causal_mask_with_spatial(
        T: int, N: int, num_history: int, device: torch.device
) -> torch.Tensor:
    """
    Creates a mask for Cross-Attention with explicit spatial dimension handling.

    Args:
        T: Number of future timesteps
        N: Number of spatial tokens per timestep
        num_history: Number of history tokens
        device: Device to create tensor on

    Returns:
        mask: Boolean tensor shape (1, 1, T*N, num_history + T)
    """
    # Query time indices: each spatial token in a time block gets the same time index
    query_time_idx = torch.arange(T, device=device).repeat_interleave(N)

    # History tokens are always visible (False = not masked): (T*N, num_history)
    history_mask = torch.zeros((T * N, num_history), dtype=torch.bool, device=device)

    # Action tokens are causally masked (True = masked out): (T*N, T)
    key_action_time_idx = torch.arange(T, device=device)
    action_mask = query_time_idx[:, None] < key_action_time_idx[None, :]

    # Concatenate: [history | actions]
    full_mask = torch.cat([history_mask, action_mask], dim=1)

    return full_mask[None, None, :, :]


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    AdaLN modulation: x * (1 + scale) + shift.

    Args:
        x: Input tensor of shape (Batch, Seq, Dim)
        shift: Shift tensor of shape (Batch, Dim)
        scale: Scale tensor of shape (Batch, Dim)

    Returns:
        Modulated tensor of shape (Batch, Seq, Dim)
    """
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


# -----------------------------------------------------------------------------
# Core Blocks
# -----------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


# -----------------------------------------------------------------------------
# Embedders
# -----------------------------------------------------------------------------


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(freq_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.freq_dim = freq_dim

    def forward(self, t_scalar: torch.Tensor) -> torch.Tensor:
        t_emb = sinusoidal_embedding(t_scalar, self.freq_dim)
        return self.fc2(F.silu(self.fc1(t_emb)))


# -----------------------------------------------------------------------------
# Simple Video Transformer (temporal encoder with a global token)
# -----------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 2.0,
            dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = MLP(dim, int(dim * mlp_ratio), dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        if self.drop is not None:
            h = self.drop(h)
        x = x + h

        # FFN
        h2 = self.ffn(self.norm2(x))
        if self.drop is not None:
            h2 = self.drop(h2)
        return x + h2


class MultiViewVideoTransformer(nn.Module):
    """Video Transformer that handles multiple camera views with cross-attention."""

    def __init__(
            self,
            in_channel: int,
            dim: int,
            depth: int = 8,
            num_heads: int = 8,
            num_cross_attn_layers: int = 2,
    ):
        super().__init__()
        self.token = nn.Parameter(torch.zeros(1, 1, dim))
        self.inp = nn.Linear(in_channel, dim)

        # Learnable view embeddings
        self.max_views = 4
        self.view_embeddings = nn.Parameter(torch.zeros(self.max_views, 1, dim))

        # Self-attention blocks (within each view)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio=2.0, dropout=0.0)
            for _ in range(depth)
        ])

        # Cross-attention blocks (across views)
        self.cross_view_layers = nn.ModuleList([
            CrossViewAttentionBlock(dim, num_heads)
            for _ in range(num_cross_attn_layers)
        ])

        self.dim = dim

    def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
        """
        Process multiple views and return fused history features.

        Args:
            views: List of tensors, each of shape [B, T, N, Cin]

        Returns:
            Fused features of shape [B, N, C] for the primary view
        """
        num_views = len(views)
        if num_views == 0:
            raise ValueError("At least one view must be provided")

        B, T, N, Cin = views[0].shape

        # Process each view through input projection
        view_features = []
        for v_idx, view in enumerate(views):
            x = self.inp(view)  # [B, T, N, C]

            # Add view-specific embedding
            view_emb = self.view_embeddings[v_idx]  # [1, C]
            x = x + view_emb[None, None, :, :]  # Broadcast to [B, T, N, C]

            # Reshape for temporal processing: [B*N, T, C]
            x = x.reshape(B * N, T, -1)

            # Add CLS token
            cls = self.token.expand(B * N, 1, self.dim)
            x = torch.cat([cls, x], dim=1)  # [B*N, T+1, C]

            # Self-attention within this view
            for block in self.blocks:
                x = block(x)

            # Extract CLS token as view summary: [B*N, C] -> [B, N, C]
            view_summary = x[:, 0, :].reshape(B, N, -1)
            view_features.append(view_summary)

        # If only one view, return directly
        if num_views == 1:
            return view_features[0]

        # Stack views for cross-attention: [B, num_views, N, C]
        stacked = torch.stack(view_features, dim=1)

        # Apply cross-view attention
        for cross_layer in self.cross_view_layers:
            stacked = cross_layer(stacked)

        # Return primary view features (first view, enriched with cross-view info)
        return stacked[:, 0, :, :]  # [B, N, C]


class CrossViewAttentionBlock(nn.Module):
    """Cross-attention block that allows views to attend to each other."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = MLP(dim, int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, num_views, N, C]
        Returns:
            [B, num_views, N, C]
        """
        B, V, N, C = x.shape

        # Reshape to process each spatial position across all views
        # [B, V, N, C] -> [B*N, V, C]
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, V, C)

        # Cross-attention: each view attends to all views
        x_norm = self.norm1(x_flat)
        attn_out, _ = self.cross_attn(x_norm, x_norm, x_norm, need_weights=False)
        x_flat = x_flat + attn_out

        # FFN
        x_flat = x_flat + self.ffn(self.norm2(x_flat))

        # Reshape back: [B*N, V, C] -> [B, V, N, C]
        return x_flat.reshape(B, N, V, C).permute(0, 2, 1, 3)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(
            self,
            x_q: torch.Tensor,
            x_kv: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_mask = None
        if mask is not None:
            attn_mask = mask.squeeze(0).squeeze(0)  # Remove batch and head dims

        output, _ = self.attn(x_q, x_kv, x_kv, attn_mask=attn_mask, need_weights=False)
        return output


class AdaLNModulator(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, 6 * dim)
        # Initialize fc2 weights to zero
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, t: torch.Tensor):
        h = F.silu(self.fc1(t))
        h = self.fc2(h)
        return torch.chunk(h, 6, dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm3 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
        )
        self.cross = CrossAttention(hidden_size, num_heads)
        self.mlp = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
        self.mod = AdaLNModulator(hidden_size)

    def forward(
            self,
            x: torch.Tensor,
            t_fea: torch.Tensor,
            context_fea: torch.Tensor,
            shape: Tuple[int, int, int, int],
            block_type: str,
            context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, N, _ = shape

        # 1. Cross-Attention: Attend to History AND Actions
        x_flat = x.reshape(B, T * N, -1)
        x_res = self.cross(x_flat, context_fea, mask=context_mask)
        x = x + x_res.reshape(B, T, N, -1)

        # 2. Factorized Self-Attention (Spatial or Temporal)
        if block_type == "spatial":
            # Reshape to (Batch * Time, N_patches, Dim)
            x_bt = x.reshape(B * T, N, -1)

            # Repeat time embedding for every frame
            t_bt = t_fea.repeat_interleave(T, dim=0)  # [B*T, C]

            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.mod(t_bt)

            # Modulate and apply self-attention
            x_tmp = modulate(self.norm1(x_bt), s_msa, sc_msa)
            y, _ = self.self_attn(x_tmp, x_tmp, x_tmp, need_weights=False)

            x_bt = x_bt + (1.0 + g_msa[:, None, :]) * y
            x_bt = x_bt + (1.0 + g_mlp[:, None, :]) * self.mlp(
                modulate(self.norm3(x_bt), s_mlp, sc_mlp)
            )

            # Reshape back: (B*T, N, C) -> (B, T, N, C)
            x = x_bt.reshape(B, T, N, -1)

        elif block_type == "temporal":
            # Reshape to (Batch * N_patches, Time, Dim)
            x_bn = x.permute(0, 2, 1, 3).reshape(B * N, T, -1)

            # Repeat time embedding for every spatial token
            t_bn = t_fea.repeat_interleave(N, dim=0)  # [B*N, C]

            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.mod(t_bn)

            # Modulate and apply self-attention
            x_tmp = modulate(self.norm1(x_bn), s_msa, sc_msa)
            y, _ = self.self_attn(x_tmp, x_tmp, x_tmp, need_weights=False)

            x_bn = x_bn + (1.0 + g_msa[:, None, :]) * y
            x_bn = x_bn + (1.0 + g_mlp[:, None, :]) * self.mlp(
                modulate(self.norm3(x_bn), s_mlp, sc_mlp)
            )

            # Reshape back: (B*N, T, C) -> (B, T, N, C)
            x = x_bn.reshape(B, N, T, -1).permute(0, 2, 1, 3)

        return x


# -----------------------------------------------------------------------------
# Main Diffusion Transformer
# -----------------------------------------------------------------------------


class DiffusionTransformer(nn.Module):
    """DiT that can handle optional action conditioning.

    Args:
        in_channel: Number of input channels (e.g., 4 for VAE latents)
        hidden_size: Hidden dimension for transformer
        num_heads: Number of attention heads
        n_layers: Number of transformer blocks
        fused_mode: If True, input/output are already in hidden_size space (no projection needed)
    """

    def __init__(
        self,
        in_channel: int,
        hidden_size: int,
        num_heads: int,
        n_layers: int,
        fused_mode: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.fused_mode = fused_mode

        if fused_mode:
            # Input already in hidden_size, no projection needed
            self.x_embedder = nn.Identity()
            output_dim = hidden_size
        else:
            # Original behavior: project from in_channel to hidden_size
            self.x_embedder = nn.Linear(in_channel, hidden_size)
            output_dim = in_channel

        self.time_encoder = TimestepEmbedder(hidden_size)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_size)
        self.final_linear = nn.Linear(hidden_size, output_dim)
        # Initialize final linear to zero
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def forward(
            self,
            x_noisy: torch.Tensor,
            history_features: torch.Tensor,
            timestep: torch.Tensor,
            action_tokens: Optional[torch.Tensor] = None,
            state_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, N, C = x_noisy.shape

        # Embed noisy input
        x = self.x_embedder(x_noisy)
        x = x.reshape(B, T * N, self.hidden_size)
        pos = get_2d_sincos_pos_embed(self.hidden_size, (T, N), x.device)
        x = x + pos
        x = x.reshape(B, T, N, self.hidden_size)

        # Time embedding
        t_fea = self.time_encoder(torch.log(timestep + 1e-8))

        # Build context: [state (optional) | history | actions (optional)]
        # State token comes first as it represents initial conditions
        context_parts = []

        # Add state tokens first (always visible, provides grounding)
        num_state = 0
        if state_tokens is not None:
            context_parts.append(state_tokens)
            num_state = state_tokens.shape[1]

        # Add history features
        context_parts.append(history_features)
        num_history = history_features.shape[1]

        # Add action tokens with causal masking
        if action_tokens is not None:
            context_parts.append(action_tokens)
            # Use mask with spatial dimension handling
            # State + history tokens are always visible, actions are causally masked
            ctx_mask = make_block_causal_mask_with_spatial(
                T, N, num_state + num_history, x.device
            )
        else:
            ctx_mask = None

        context_fea = torch.cat(context_parts, dim=1)

        # Transformer blocks
        for i, block in enumerate(self.blocks):
            mode = "spatial" if i % 2 == 0 else "temporal"
            x = block(
                x,
                t_fea=t_fea,
                context_fea=context_fea,
                shape=(B, T, N, C),
                block_type=mode,
                context_mask=ctx_mask,
            )

        x = self.final_norm(x)
        return self.final_linear(x)
