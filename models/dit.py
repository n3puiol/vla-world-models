from typing import Tuple, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = MLP(dim, int(dim * mlp_ratio), dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        # Self-attention with Flash Attention
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        h = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        h = h.transpose(1, 2).reshape(B, N, C)
        h = self.out_proj(h)
        x = x + h

        # FFN
        x = x + self.ffn(self.norm2(x))
        return x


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
    """Cross-attention block that allows views to attend to each other (Flash Attention)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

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

        # Cross-attention with Flash Attention
        x_norm = self.norm1(x_flat)
        q = self.q_proj(x_norm).reshape(B * N, V, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_norm).reshape(B * N, V, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).reshape(B * N, V, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B * N, V, C)
        attn_out = self.out_proj(attn_out)
        x_flat = x_flat + attn_out

        # FFN
        x_flat = x_flat + self.ffn(self.norm2(x_flat))

        # Reshape back: [B*N, V, C] -> [B, V, N, C]
        return x_flat.reshape(B, N, V, C).permute(0, 2, 1, 3)


class CrossAttention(nn.Module):
    """Cross-attention using scaled_dot_product_attention (Flash Attention when available)."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(
            self,
            x_q: torch.Tensor,
            x_kv: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, C = x_q.shape
        _, S, _ = x_kv.shape

        q = self.q_proj(x_q).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_kv).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_kv).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        # Convert boolean mask to attention bias if provided
        attn_mask = None
        if mask is not None:
            # mask shape: [1, 1, N, S] with True = masked out
            attn_mask = mask.squeeze(0).expand(B, self.num_heads, -1, -1)
            attn_mask = torch.where(attn_mask, float("-inf"), 0.0)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        out = out.transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)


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
        assert(block_type in ["spatial", "temporal"])
        assert(x_image.shape == x_video.shape)

        b, t, c, n = x_image.shape

        if state is not None:
            context = torch.cat([state, history], dim=1)
        else:
            context = history

        x_image = x_image.reshape(b, t * c, n)
        x_image = x_image + self.cross1(x_image, context, mask=context_mask)
        x_image = x_image.reshape(b, t, c, n)

        x_video = x_video.reshape(b, t * c, n)
        x_video = x_video + self.cross2(x_video, context, mask=context_mask)
        x_video = x_video.reshape(b, t, c, n)

        # 2. Factorized Self-Attention (Spatial or Temporal)
        if block_type == "spatial":
            # Spatial: [B, T, C, N] -> [B*T, C, N]
            x_image_bt = x_image.reshape(b * t, c, n)
            x_video_bt = x_video.reshape(b * t, c, n)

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

            x_image_bt = x_image_bt + (1.0 + g_msa_i[:, None, :]) * y[:, :c, :]
            x_image_bt = x_image_bt + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
                modulate(self.norm3(x_image_bt), s_mlp_i, sc_mlp_i)
            )
            x_video_bt = x_video_bt + (1.0 + g_msa_v[:, None, :]) * y[:, c:, :]
            x_video_bt = x_video_bt + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
                modulate(self.norm4(x_video_bt), s_mlp_v, sc_mlp_v)
            )

            x_image = x_image_bt.reshape(b, t, c, n)
            x_video = x_video_bt.reshape(b, t, c, n)

        else:  # temporal
            # Temporal: [B, T, C, N] -> [B*C, T, N] (attend across time for each spatial token)
            x_image_bc = x_image.permute(0, 2, 1, 3).reshape(b * c, t, n)
            x_video_bc = x_video.permute(0, 2, 1, 3).reshape(b * c, t, n)

            # Conditioning: [B, N] -> [B*C, N] (broadcast timestep embedding to each spatial token)
            t_bc = t_embedding.repeat_interleave(c, dim=0)
            if actions is not None:
                # actions: [B, T, N] -> expand to [B, C, T, N] -> [B*C, T, N] -> mean over T -> [B*C, N]
                actions_bc = actions[:, None, :, :].expand(b, c, t, n).reshape(b * c, t, n).mean(dim=1)
                t_bc = t_bc + actions_bc

            s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bc)
            s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bc)

            x_i_tmp = modulate(self.norm1(x_image_bc), s_msa_i, sc_msa_i)
            x_v_tmp = modulate(self.norm2(x_video_bc), s_msa_v, sc_msa_v)
            x_tmp = torch.cat([x_i_tmp, x_v_tmp], dim=1)
            y = self.attn(x_tmp, x_tmp)

            x_image_bc = x_image_bc + (1.0 + g_msa_i[:, None, :]) * y[:, :t, :]
            x_image_bc = x_image_bc + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
                modulate(self.norm3(x_image_bc), s_mlp_i, sc_mlp_i)
            )
            x_video_bc = x_video_bc + (1.0 + g_msa_v[:, None, :]) * y[:, t:, :]
            x_video_bc = x_video_bc + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
                modulate(self.norm4(x_video_bc), s_mlp_v, sc_mlp_v)
            )

            # Reshape back: [B*C, T, N] -> [B, C, T, N] -> [B, T, C, N]
            x_image = x_image_bc.reshape(b, c, t, n).permute(0, 2, 1, 3)
            x_video = x_video_bc.reshape(b, c, t, n).permute(0, 2, 1, 3)

        return x_image, x_video


# -----------------------------------------------------------------------------
# Main Diffusion Transformer
# -----------------------------------------------------------------------------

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

        # Add positional embeddings
        b, t, n, c = x_image.shape
        pos = get_2d_sincos_pos_embed(self.hidden_size, (t, n), x_image.device)
        x_image = x_image + pos
        x_video = x_video + pos

        t_embedding = self.time_encoder(torch.log(timestep + 1e-8))

        image_history_features = self.image_encoder(image_history)
        video_history_features = self.video_encoder(video_history)

        # Flatten temporal and spatial dimensions
        b, t, n, c = image_history_features.shape
        img_hist_flat = image_history_features.reshape(b, t * n, c)
        vid_hist_flat = video_history_features.reshape(b, t * n, c)

        # Concatenate and fuse with transformer (with gradient checkpointing)
        history_features = torch.cat([img_hist_flat, vid_hist_flat], dim=1)
        for fusion_block in self.history_fusion_transformer:
            if self.training:
                history_features = checkpoint(fusion_block, history_features, use_reentrant=False)
            else:
                history_features = fusion_block(history_features)

        context_mask = None

        # Transformer blocks with gradient checkpointing
        for i, block in enumerate(self.blocks):
            mode = "spatial" if i % 2 == 0 else "temporal"

            def create_block_forward(block, mode):
                def block_forward(x_img, x_vid, t_emb, hist, state, actions, ctx_mask):
                    return block(
                        x_image=x_img,
                        x_video=x_vid,
                        t_embedding=t_emb,
                        history=hist,
                        state=state,
                        actions=actions,
                        block_type=mode,
                        context_mask=ctx_mask,
                    )
                return block_forward

            if self.training:
                x_image, x_video = checkpoint(
                    create_block_forward(block, mode),
                    x_image, x_video, t_embedding, history_features,
                    state_tokens, action_tokens, context_mask,
                    use_reentrant=False,
                )
            else:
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

        x_image = self.final_image_norm(x_image)
        x_image = self.final_image_linear(x_image)
        x_video = self.final_video_norm(x_video)
        x_video = self.final_video_linear(x_video)
        return x_image, x_video
