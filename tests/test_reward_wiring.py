"""--reward value_head in the branching harness and the closed loop: a saved
LatentValueHead ensemble loads against the world model it was trained on,
drives one gradient refinement decision, and the old args hash is unchanged."""

import argparse
import types

import numpy as np
import pytest
import torch

from data.utils import NormStat
from reward.value_head import LatentValueHead, ProvenanceMismatch, ValueHeadConfig, ValueHeadReward
from scripts.refinement import ActionSpaceMapper, Dreamer, KnotLayout, RefineConfig, refine

WM = {"state_dict_sha256": "a" * 64, "weights": "raw", "path": "wm.pt", "step": 1}
LAYOUT = KnotLayout(chunk_start=1, action_offsets=[0, 3, 6, 9, 12],
                    future_offsets=[0, 3, 6, 9, 12], n_exec=8)


def _mapper():
    s = NormStat(mean=np.array([256.0, 256.0]), std=np.array([100.0, 100.0]),
                 min=np.array([0.0, 0.0]), max=np.array([512.0, 512.0]))
    return ActionSpaceMapper(s, s, torch.device("cpu"))


def _saved_head(tmp_path, predictor):
    with torch.no_grad():
        n, c = predictor.encode_history(torch.zeros(1, 1, 224, 224, 3)).shape[2:]
    torch.manual_seed(0)
    cfg = ValueHeadConfig(latent_channels=c, num_tokens=n, d_model=32, n_layers=1, n_heads=2)
    heads = [LatentValueHead(cfg) for _ in range(3)]
    path = tmp_path / "head.pt"
    ValueHeadReward(heads, world_model=WM, frame_indices=[3]).save(path)
    return path


def test_harness_builder_and_closed_loop_refinement(tmp_path, tiny_predictor):
    from scripts.branching_validation import REWARD_BUILDERS

    path = _saved_head(tmp_path, tiny_predictor)
    tiny_predictor.checkpoint_info = dict(WM)
    wm = types.SimpleNamespace(predictor=tiny_predictor)
    args = argparse.Namespace(value_head=str(path), value_head_k=0.5)
    reward = REWARD_BUILDERS["value_head"](args, wm, torch.device("cpu"))
    assert reward.k == 0.5 and reward.differentiable

    dreamer = Dreamer(tiny_predictor, reward, denoise_steps=2, autocast_dtype=None,
                      reward_frame_indices=[3])
    torch.manual_seed(1)
    hist = tiny_predictor.encode_history(torch.rand(1, 5, 224, 224, 3) * 2 - 1)
    cur = hist[0, -1]
    chunk = 200.0 + 50.0 * torch.rand(16, 2)
    cfg = RefineConfig(trigger="absolute", theta=1e9, K=2, accept_noise_draws=2)
    refined, stats = refine("refine", chunk, dreamer, _mapper(), hist, torch.tensor([256.0, 256.0]),
                            LAYOUT, cfg, current_latent=cur)
    assert stats.triggered and all(np.isfinite(stats.grad_norms))
    assert refined.shape == chunk.shape


def test_value_head_refuses_other_world_model(tmp_path, tiny_predictor):
    path = _saved_head(tmp_path, tiny_predictor)
    tiny_predictor.checkpoint_info = dict(WM, weights="ema")
    with pytest.raises(ProvenanceMismatch):
        ValueHeadReward.load(path, predictor=tiny_predictor)


def test_closed_loop_args_hash_unchanged_for_global_latent():
    from scripts.closed_loop_eval import args_hash

    base = {"condition": "refine", "theta": 0.8, "seed_base": 1000}
    old = argparse.Namespace(**base)
    new = argparse.Namespace(**base, reward="global_latent", value_head=None, value_head_k=None)
    assert args_hash(old) == args_hash(new)
    head = argparse.Namespace(**base, reward="value_head", value_head="h.pt", value_head_k=None)
    assert args_hash(head) != args_hash(old)
