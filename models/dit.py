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
    return emb.reshape(1, t, n, embed_dim)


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


# class DiTBlock(nn.Module):
#     def __init__(self, hidden_size: int, num_heads: int):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.norm3 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.norm4 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.attn = CrossAttention(hidden_size, num_heads)
#         self.cross1 = CrossAttention(hidden_size, num_heads)
#         self.cross2 = CrossAttention(hidden_size, num_heads)
#         self.mlp1 = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
#         self.mlp2 = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
#         self.mod1 = AdaLNModulator(hidden_size)
#         self.mod2 = AdaLNModulator(hidden_size)
#
#     def forward(
#             self,
#             x_image: torch.Tensor,
#             x_video: torch.Tensor,
#             t_embedding: torch.Tensor,
#             history: torch.Tensor,
#             block_type: str,
#             state: Optional[torch.Tensor] = None,
#             actions: Optional[torch.Tensor] = None,
#             context_mask: Optional[torch.Tensor] = None,
#     ) -> tuple[torch.Tensor, torch.Tensor]:
#         b, t, c, n = x_image.shape
#         print(f"x_image shape: {x_image.shape}, x_video shape: {x_video.shape}")
#
#         if state is not None:
#             context = torch.cat([state, history], dim=1)
#         else:
#             context = history
#
#         x_image = x_image.reshape(b, t * c, n)
#         x_image = x_image + self.cross1(x_image, context, mask=context_mask)
#         x_image = x_image.reshape(b, t, c, n)
#
#         x_video = x_video.reshape(b, t * c, n)
#         x_video = x_video + self.cross2(x_video, context, mask=context_mask)
#         x_video = x_video.reshape(b, t, c, n)
#
#         print(f"x_image shape after cross-attn: {x_image.shape}, x_video shape after cross-attn: {x_video.shape}")
#
#         # 2. Factorized Self-Attention (Spatial or Temporal)
#         if block_type == "spatial":
#             x_image_bt = x_image.reshape(b * t, c, n)
#             x_video_bt = x_video.reshape(b * t, c, n)
#
#             # Repeat time embedding for every frame
#             t_bt = t_embedding.repeat_interleave(t, dim=0)  # [B*T, C]
#             if actions is not None:
#                 t_bt = t_bt + actions.reshape(b * t, n)
#
#             s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bt)
#             s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bt)
#
#             # Modulate and apply self-attention
#             x_i_tmp = modulate(self.norm1(x_image_bt), s_msa_i, sc_msa_i)
#             x_v_tmp = modulate(self.norm2(x_video_bt), s_msa_v, sc_msa_v)
#             x_tmp = torch.cat([x_i_tmp, x_v_tmp], dim=1)
#             y = self.attn(x_tmp, x_tmp)
#
#             x_image_bt = x_image_bt + (1.0 + g_msa_i[:, None, :]) * y[:, :c, :]
#             x_image_bt = x_image_bt + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
#                 modulate(self.norm3(x_image_bt), s_mlp_i, sc_mlp_i)
#             )
#             x_video_bt = x_video_bt + (1.0 + g_msa_v[:, None, :]) * y[:, c:, :]
#             x_video_bt = x_video_bt + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
#                 modulate(self.norm4(x_video_bt), s_mlp_v, sc_mlp_v)
#             )
#
#             x_image = x_image_bt.reshape(b, t, c, n)
#             x_video = x_video_bt.reshape(b, t, c, n)
#
#         elif block_type == "temporal":
#             x_image_bc = x_image.permute(0, 3, 1, 2).reshape(b * c, t, n)
#             x_video_bc = x_video.permute(0, 3, 1, 2).reshape(b * c, t, n)
#
#             # Repeat time embedding for every frame
#             t_bc = t_embedding.repeat_interleave(c, dim=0)
#             if actions is not None:
#                 t_bc = t_bc.permute(1, 0) + actions.permute(0, 2, 1).reshape(b * n, t)
#             print(f"t_bn shape: {t_bc.shape}")
#
#             s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bn)
#             s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bn)
#             print(f"s_msa_i shape: {s_msa_i.shape}, sc_msa_i shape: {sc_msa_i.shape}")
#             print(f"s_msa_v shape: {s_msa_v.shape}, sc_msa_v shape: {sc_msa_v.shape}")
#             print(f"x_image_bn shape: {x_image_bn.shape}, x_video_bn shape: {x_video_bn.shape}")
#
#             # Modulate and apply self-attention
#             x_i_tmp = modulate(self.norm1(x_image_bn), s_msa_i, sc_msa_i)
#             x_v_tmp = modulate(self.norm2(x_video_bn), s_msa_v, sc_msa_v)
#             x_tmp = torch.cat([x_i_tmp, x_v_tmp], dim=1)
#             y = self.attn(x_tmp, x_tmp)
#             print(f"y shape: {y.shape}")
#
#             x_image_bn = x_image_bn + (1.0 + g_msa_i[:, None, :]) * y
#             x_image_bn = x_image_bn + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
#                 modulate(self.norm3(x_image_bn), s_mlp_i, sc_mlp_i)
#             )
#             x_video_bn = x_video_bn + (1.0 + g_msa_v[:, None, :]) * y
#             x_video_bn = x_video_bn + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
#                 modulate(self.norm4(x_video_bn), s_mlp_v, sc_mlp_v)
#             )
#
#             x_image = x_image_bn.reshape(b, n, t, c_i).permute(0, 2, 3, 1)
#             x_video = x_video_bn.reshape(b, n, t, c_v).permute(0, 2, 3, 1)
#
#         return x_image, x_video


class DiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm3 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm4 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = CrossAttention(hidden_size, num_heads)
        self.cross1 = CrossAttention(hidden_size, num_heads)
        self.cross2 = CrossAttention(hidden_size, num_heads)
        self.mlp1 = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
        self.mlp2 = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
        self.mod1 = AdaLNModulator(hidden_size)
        self.mod2 = AdaLNModulator(hidden_size)

    def forward(
            self,
            x_image: torch.Tensor,
            x_video: torch.Tensor,
            t_embedding: torch.Tensor,
            history: torch.Tensor,
            block_type: str,
            state: Optional[torch.Tensor] = None,
            actions: Optional[torch.Tensor] = None,
            context_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c_i, n = x_image.shape
        _, _, c_v, _ = x_video.shape

        if state is not None:
            context = torch.cat([state, history], dim=1)
        else:
            context = history

        x_image = x_image.reshape(b, t * c_i, n)
        x_image = x_image + self.cross1(x_image, context, mask=context_mask)
        x_image = x_image.reshape(b, t, c_i, n)

        x_video = x_video.reshape(b, t * c_v, n)
        x_video = x_video + self.cross2(x_video, context, mask=context_mask)
        x_video = x_video.reshape(b, t, c_v, n)

        # 2. Factorized Self-Attention (Spatial or Temporal)
        # if block_type == "spatial":
        # Spatial: [B, T, C, N] -> [B*T, C, N]
        x_image_bt = x_image.reshape(b * t, c_i, n)
        x_video_bt = x_video.reshape(b * t, c_v, n)

        # Conditioning: [B, N] -> [B*T, N]
        t_bt = t_embedding.repeat_interleave(t, dim=0)
        if actions is not None:
            # actions: [B, T, N] -> [B*T, N]
            t_bt = t_bt + actions.reshape(b * t, n)

        s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bt)
        s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bt)

        x_i_tmp = modulate(self.norm1(x_image_bt), s_msa_i, sc_msa_i)
        x_v_tmp = modulate(self.norm2(x_video_bt), s_msa_v, sc_msa_v)
        x_tmp = torch.cat([x_i_tmp, x_v_tmp], dim=1)
        y = self.attn(x_tmp, x_tmp)

        x_image_bt = x_image_bt + (1.0 + g_msa_i[:, None, :]) * y[:, :c_i, :]
        x_image_bt = x_image_bt + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
            modulate(self.norm3(x_image_bt), s_mlp_i, sc_mlp_i)
        )
        x_video_bt = x_video_bt + (1.0 + g_msa_v[:, None, :]) * y[:, c_i:, :]
        x_video_bt = x_video_bt + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
            modulate(self.norm4(x_video_bt), s_mlp_v, sc_mlp_v)
        )

        x_image = x_image_bt.reshape(b, t, c_i, n)
        x_video = x_video_bt.reshape(b, t, c_v, n)

        # elif block_type == "temporal":
        #     # Temporal: [B, T, C, N] -> [B*C, T, N]
        #     x_image_bc = x_image.permute(0, 2, 1, 3).reshape(b * c_i, t, n)
        #     x_video_bc = x_video.permute(0, 2, 1, 3).reshape(b * c_v, t, n)
        #
        #     # Conditioning: [B, N] -> [B*C_i, N] and [B*C_v, N]
        #     t_bc_i = t_embedding.repeat_interleave(c_i, dim=0)
        #     t_bc_v = t_embedding.repeat_interleave(c_v, dim=0)
        #
        #     # Actions: [B, T, N] -> need to align with [B*C, T, N]
        #     if actions is not None:
        #         # Expand actions to match: [B, T, N] -> [B, C, T, N] -> [B*C, T, N]
        #         actions_i = actions.unsqueeze(1).expand(b, c_i, t, n).reshape(b * c_i, t, n)
        #         actions_v = actions.unsqueeze(1).expand(b, c_v, t, n).reshape(b * c_v, t, n)
        #
        #     s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bc_i)
        #     s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bc_v)
        #
        #     # Modulate - now shapes are correct: x is [B*C, T, N], modulation is [B*C, N]
        #     x_i_tmp = modulate(self.norm1(x_image_bc), s_msa_i, sc_msa_i)  # [B*C_i, T, N]
        #     x_v_tmp = modulate(self.norm2(x_video_bc), s_msa_v, sc_msa_v)  # [B*C_v, T, N]
        #
        #     # Self-attention per stream (can't concat different batch sizes)
        #     y_i = self.attn(x_i_tmp, x_i_tmp)  # [B*C_i, T, N]
        #     y_v = self.attn(x_v_tmp, x_v_tmp)  # [B*C_v, T, N]
        #
        #     # Apply gating with per-timestep action modulation
        #     if actions is not None:
        #         x_image_bc = x_image_bc + (1.0 + g_msa_i[:, None, :] + actions_i) * y_i
        #         x_image_bc = x_image_bc + (1.0 + g_mlp_i[:, None, :] + actions_i) * self.mlp1(
        #             modulate(self.norm3(x_image_bc), s_mlp_i, sc_mlp_i)
        #         )
        #         x_video_bc = x_video_bc + (1.0 + g_msa_v[:, None, :] + actions_v) * y_v
        #         x_video_bc = x_video_bc + (1.0 + g_mlp_v[:, None, :] + actions_v) * self.mlp2(
        #             modulate(self.norm4(x_video_bc), s_mlp_v, sc_mlp_v)
        #         )
        #     else:
        #         x_image_bc = x_image_bc + (1.0 + g_msa_i[:, None, :]) * y_i
        #         x_image_bc = x_image_bc + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
        #             modulate(self.norm3(x_image_bc), s_mlp_i, sc_mlp_i)
        #         )
        #         x_video_bc = x_video_bc + (1.0 + g_msa_v[:, None, :]) * y_v
        #         x_video_bc = x_video_bc + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
        #             modulate(self.norm4(x_video_bc), s_mlp_v, sc_mlp_v)
        #         )
        #
        #     # Reshape back: [B*C, T, N] -> [B, C, T, N] -> [B, T, C, N]
        #     x_image = x_image_bc.reshape(b, c_i, t, n).permute(0, 2, 1, 3)
        #     x_video = x_video_bc.reshape(b, c_v, t, n).permute(0, 2, 1, 3)

        return x_image, x_video

# -----------------------------------------------------------------------------
# Main Diffusion Transformer
# -----------------------------------------------------------------------------

# class LatentConverter(nn.Module):
#     def __init__(self, channels=6, hidden_dim=32):
#         super().__init__()
#
#         # Decoder: [B, 6, 256, 1024] → [B, 6, 4, 784]
#         self.decoder = nn.Sequential(
#             nn.Conv2d(channels, hidden_dim, kernel_size=3, padding=1),
#             nn.SiLU(),
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=4, stride=4, padding=0),  # 256→64, 1024→256
#             nn.SiLU(),
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=4, stride=4, padding=0),  # 64→16, 256→64
#             nn.SiLU(),
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
#             nn.SiLU(),
#             nn.Conv2d(hidden_dim, channels, kernel_size=1),
#             nn.AdaptiveAvgPool2d((4, 784))  # Ensure exact output size
#         )
#
#         # Encoder: [B, 6, 4, 784] → [B, 6, 256, 1024]
#         self.encoder = nn.Sequential(
#             nn.Conv2d(channels, hidden_dim, kernel_size=3, padding=1),
#             nn.SiLU(),
#             nn.Upsample(scale_factor=(8, 2), mode='bilinear', align_corners=False),  # 4→32, 784→1568
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
#             nn.SiLU(),
#             nn.Upsample(scale_factor=(8, 1), mode='bilinear', align_corners=False),  # 32→256, 1568→1568
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
#             nn.SiLU(),
#             nn.Conv2d(hidden_dim, channels, kernel_size=1),
#             nn.AdaptiveAvgPool2d((256, 1024))  # Ensure exact output size
#         )
#
#     def encode(self, x):
#         """[B, 6, 4, 784] → [B, 6, 256, 1024]"""
#         return self.encoder(x)
#
#     def decode(self, x):
#         """[B, 6, 256, 1024] → [B, 6, 4, 784]"""
#         return self.decoder(x)
#
#     def forward(self, x, mode='encode'):
#         if mode == 'encode':
#             return self.encode(x)
#         elif mode == 'decode':
#             return self.decode(x)
#         else:
#             raise ValueError(f"Mode must be 'encode' or 'decode', got {mode}")


class DiffusionTransformer(nn.Module):
    """DiT that can handle optional action conditioning.

    Args:
        in_channel: Number of input channels
        hidden_size: Hidden dimension for transformer
        num_heads: Number of attention heads
        n_layers: Number of transformer blocks
    """

    def __init__(
            self,
            in_channel: int,
            hidden_size: int,
            num_heads: int,
            n_layers: int,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        self.time_encoder = TimestepEmbedder(hidden_size)
        self.image_encoder = nn.Linear(in_channel, hidden_size)
        self.video_encoder = nn.Linear(hidden_size, hidden_size)

        # self.image_encoder = LatentConverter()

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads)
            for _ in range(n_layers)
        ])

        # Transformer for fusing image and video history
        self.history_fusion_transformer = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, mlp_ratio=2.0)
            for _ in range(2)
        ])

        self.final_image_norm = nn.LayerNorm(hidden_size)
        self.final_image_linear = nn.Linear(hidden_size, in_channel)
        self.final_video_norm = nn.LayerNorm(hidden_size)
        self.final_video_linear = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.final_image_linear.weight)
        nn.init.zeros_(self.final_image_linear.bias)
        nn.init.zeros_(self.final_video_linear.weight)
        nn.init.zeros_(self.final_video_linear.bias)

    def forward(
            self,
            x_image_noisy: torch.Tensor,
            x_video_noisy: torch.Tensor,
            image_history: torch.Tensor,
            video_history: torch.Tensor,
            timestep: torch.Tensor,
            action_tokens: Optional[torch.Tensor] = None,
            state_tokens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_image = self.image_encoder(x_image_noisy)
        x_video = self.video_encoder(x_video_noisy)
        print(f"x_image shape: {x_image.shape}, x_video shape: {x_video.shape}")

        # Add positional embeddings
        b, t, n_img, c = x_image.shape
        pos_image = get_2d_sincos_pos_embed(self.hidden_size, (t, n_img), x_image.device)
        x_image = x_image + pos_image

        _, _, n_vid, _ = x_video.shape
        pos_video = get_2d_sincos_pos_embed(self.hidden_size, (t, n_vid), x_video.device)
        x_video = x_video + pos_video

        t_embedding = self.time_encoder(torch.log(timestep + 1e-8))

        image_history_features = self.image_encoder(image_history)
        video_history_features = self.video_encoder(video_history)
        print(
            f"image_history_features shape: {image_history_features.shape}, video_history_features shape: {video_history_features.shape}")

        # Flatten temporal and spatial dimensions
        b, t_hist, n_img_hist, c = image_history_features.shape
        _, _, n_vid_hist, _ = video_history_features.shape
        img_hist_flat = image_history_features.reshape(b, t_hist * n_img_hist, c)
        vid_hist_flat = video_history_features.reshape(b, t_hist * n_vid_hist, c)

        # Concatenate and fuse with transformer
        history_features = torch.cat([img_hist_flat, vid_hist_flat], dim=1)
        for block in self.history_fusion_transformer:
            history_features = block(history_features)

        context_mask = None

        # Transformer blocks
        for i, block in enumerate(self.blocks):
            mode = "spatial" if i % 2 == 0 else "temporal"
            x_image, x_video = block(
                x_image=x_image,
                x_video=x_video,
                t_embedding=t_embedding,
                history=history_features,
                state=state_tokens,
                actions=action_tokens,
                block_type=mode,
                context_mask=context_mask,
            )
        print(f"x_image shape after blocks: {x_image.shape}, x_video shape after blocks: {x_video.shape}")

        # x_image = self.image_encoder(x_image, mode='decode')
        print(f"x_image shape: {x_image.shape}, x_video shape: {x_video.shape}")
        x_image = self.final_image_norm(x_image)
        x_image = self.final_image_linear(x_image)
        x_video = self.final_video_norm(x_video)
        x_video = self.final_video_linear(x_video)
        return x_image, x_video
