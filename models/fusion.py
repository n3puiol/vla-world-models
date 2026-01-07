import torch
import torch.nn as nn

class Fusion(nn.Module):
    """Cross-attention block for fusing VAE and VJEPA2 features."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_vae = nn.LayerNorm(dim, eps=1e-6)
        self.norm_vjepa = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(
            self,
            vae_features: torch.Tensor,
            vjepa_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            vae_features: [B, N_vae, C] - VAE encoded features (query)
            vjepa_features: [B, N_vjepa, C] - VJEPA2 encoded features (key/value)

        Returns:
            fused_features: [B, N_vae, C]
        """
        # Cross-attention: VAE features attend to VJEPA features
        vae_norm = self.norm_vae(vae_features)
        vjepa_norm = self.norm_vjepa(vjepa_features)

        attn_out, _ = self.cross_attn(
            vae_norm, vjepa_norm, vjepa_norm, need_weights=False
        )
        vae_features = vae_features + attn_out

        # MLP
        vae_features = vae_features + self.mlp(self.norm_out(vae_features))

        return vae_features
