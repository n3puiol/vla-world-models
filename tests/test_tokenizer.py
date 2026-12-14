"""Review 1.1: the legacy tokenizer is permutation invariant across dimensions
(documented behaviour of old checkpoints); dim_aware_tokens is not."""

import torch

from models.tokenizer import ScalarTokenizer


def _pooled(tok: ScalarTokenizer, x: torch.Tensor) -> torch.Tensor:
    tokens, _ = tok(x)
    return tokens.mean(dim=-2)


def test_legacy_tokenizer_is_permutation_invariant():
    torch.manual_seed(0)
    tok = ScalarTokenizer(hidden_size=16, max_dim=4, dim_aware=False)
    x = torch.tensor([[0.3, -0.5]])
    assert torch.allclose(_pooled(tok, x), _pooled(tok, x.flip(-1)), atol=1e-6)


def test_dim_aware_tokenizer_distinguishes_dimensions():
    torch.manual_seed(0)
    tok = ScalarTokenizer(hidden_size=16, max_dim=4, dim_aware=True)
    x = torch.tensor([[0.3, -0.5]])
    assert not torch.allclose(_pooled(tok, x), _pooled(tok, x.flip(-1)), atol=1e-4)


def test_legacy_mode_matches_original_formula():
    torch.manual_seed(0)
    tok = ScalarTokenizer(hidden_size=16, max_dim=4)
    x = torch.randn(2, 3, 4)
    expected = tok.scalar_embed(x.unsqueeze(-1)) + tok.dim_pos_embed(torch.arange(4))
    tokens, _ = tok(x)
    assert torch.equal(tokens, expected)


def test_both_modes_share_state_dict_keys():
    a = ScalarTokenizer(16, 4, dim_aware=False).state_dict().keys()
    b = ScalarTokenizer(16, 4, dim_aware=True).state_dict().keys()
    assert list(a) == list(b)


def test_predictor_action_embedding_permutation(tiny_predictor):
    from models.predictor import Predictor
    from tests.conftest import randomize, tiny_config

    a = torch.tensor([[[0.3, -0.5]]])
    legacy = tiny_predictor
    assert torch.allclose(legacy._embed_actions(a), legacy._embed_actions(a.flip(-1)), atol=1e-5)
    new = randomize(Predictor(tiny_config(dim_aware_tokens=True)))
    assert not torch.allclose(new._embed_actions(a), new._embed_actions(a.flip(-1)), atol=1e-4)
