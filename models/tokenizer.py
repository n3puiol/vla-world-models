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

    Legacy mode (dim_aware=False): the dimension embedding is added after the
    MLP. Mean pooling over dimensions then gives mean_i MLP(d_i) + const, which
    is invariant to permuting the dimensions (review 1.1).

    dim_aware=True: the dimension embedding enters before the nonlinearity,
        token_i = Linear2(GELU(Linear1(d_i) + dim_pos_embed[i]))
    i.e. MLP(d_i * w + b + E_i), so pooled tokens depend on which value sits
    in which slot. Same parameters and state-dict keys as the legacy mode.
    """

    def __init__(self, hidden_size: int, max_dim: int = 32, dim_aware: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_dim = max_dim
        self.dim_aware = dim_aware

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

        dim_indices = torch.arange(D, device=x.device)
        dim_embed = self.dim_pos_embed(dim_indices)  # [D, hidden_size]

        if self.dim_aware:
            lin1, act, lin2 = self.scalar_embed
            tokens = lin2(act(lin1(x.unsqueeze(-1)) + dim_embed))
            return tokens, mask

        # [... , D, 1] -> [..., D, hidden_size]
        tokens = self.scalar_embed(x.unsqueeze(-1))

        # Add dimension positional encoding: [D, hidden_size]
        tokens = tokens + dim_embed

        return tokens, mask
