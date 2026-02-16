"""
Scalar tokenizer for variable-dimension action and state vectors.

Each scalar dimension becomes its own token via a shared MLP + learned
dimension positional embedding. This allows the model to handle different
action_dim / state_dim across datasets.
"""

import torch
import torch.nn as nn


class ScalarTokenizer(nn.Module):
    """
    Tokenizes a variable-length vector of scalars into a sequence of tokens.

    Each scalar dimension d_i becomes:
        token_i = MLP(d_i) + dim_pos_embed[i]

    The MLP is shared across all dimensions. Dimension identity comes
    from the learned positional embedding.
    """

    def __init__(self, hidden_size: int, max_dim: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_dim = max_dim

        # Shared scalar-to-token projection
        self.scalar_embed = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Learned dimension positional encoding
        self.dim_pos_embed = nn.Embedding(max_dim, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: Input with variable last dimension D.
               Actions: [B, T, D], State: [B, D]
            mask: Boolean mask, same shape as x. True = real, False = padding.

        Returns:
            tokens: [..., D, hidden_size]
            mask: passed through unchanged
        """
        D = x.shape[-1]

        if D > self.max_dim:
            raise ValueError(
                f"Input dimension {D} exceeds max_dim {self.max_dim}. "
                f"Increase max_action_dim or max_state_dim in config."
            )

        # [... , D, 1] -> [..., D, hidden_size]
        tokens = self.scalar_embed(x.unsqueeze(-1))

        # Add dimension positional encoding: [D, hidden_size]
        dim_indices = torch.arange(D, device=x.device)
        tokens = tokens + self.dim_pos_embed(dim_indices)

        return tokens, mask
