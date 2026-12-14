"""--legacy_refinement must reproduce the pre-review loop bit for bit.

_old_* below are verbatim copies of the pre-review Dreamer.score,
refine_gradient and refine_best_of_n (git: scripts/refinement.py before the
review fixes), run on CPU with autocast disabled.
"""

import numpy as np
import torch

from data.utils import NormStat
from scripts.refinement import (
    ActionSpaceMapper,
    Dreamer,
    RefineConfig,
    _apply_knot_deltas,
    _should_refine,
    legacy_layout,
    refine,
)

KNOTS = [1, 4, 7, 10, 13]


class _Reward:
    def calibrated(self, latents):
        return latents.float().mean(dim=(-1, -2)) * 3.0


def _old_score(predictor, reward, history_latents, model_actions, state_norm, noise, use_grad=False):
    b = model_actions.shape[0]
    hist = history_latents.expand(b, -1, -1, -1)
    state = state_norm.expand(b, -1)
    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    with ctx:
        dreamed = predictor.dream(
            image_history_latents=hist, actions=model_actions, state=state,
            action_mask=torch.ones_like(model_actions, dtype=torch.bool),
            state_mask=torch.ones_like(state, dtype=torch.bool),
            denoise_steps=2, noise=noise.expand(b, -1, -1, -1), use_grad_checkpointing=use_grad,
        )
    return reward.calibrated(dreamed[:, -1:]).mean(dim=-1)


def _old_refine_gradient(predictor, reward, chunk_env, mapper, hist, state_env, noise_shape,
                         theta, K, lr, max_delta, accept_margin):
    noise = torch.randn(*noise_shape)
    state_norm = mapper.env_to_model_state(state_env).unsqueeze(0)
    knots0 = mapper.env_to_model_action(chunk_env[KNOTS])
    with torch.no_grad():
        r0 = _old_score(predictor, reward, hist, knots0.unsqueeze(0), state_norm, noise)[0].item()
    if not _should_refine(r0, theta, "absolute", None, 0.0):
        return chunk_env, r0, r0, False
    knots = knots0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([knots], lr=lr)
    for _ in range(K):
        optimizer.zero_grad()
        r = _old_score(predictor, reward, hist, knots.unsqueeze(0), state_norm, noise, use_grad=True)[0]
        (-r).backward()
        optimizer.step()
        with torch.no_grad():
            knots.data = knots0 + (knots.data - knots0).clamp(-max_delta, max_delta)
            knots.clamp_(-1.0, 1.0)
    with torch.no_grad():
        r1 = _old_score(predictor, reward, hist, knots.unsqueeze(0), state_norm, noise)[0].item()
    accepted = r1 > r0 + accept_margin
    if accepted:
        deltas_env = mapper.model_to_env_action(knots.detach()) - mapper.model_to_env_action(knots0)
        return _apply_knot_deltas(chunk_env, KNOTS, deltas_env, 0.0, 512.0), r0, r1, True
    return chunk_env, r0, r1, False


def _old_best_of_n(predictor, reward, chunk_env, mapper, hist, state_env, noise_shape,
                   theta, n, sigma, max_delta, accept_margin):
    noise = torch.randn(*noise_shape)
    state_norm = mapper.env_to_model_state(state_env).unsqueeze(0)
    knots0 = mapper.env_to_model_action(chunk_env[KNOTS])
    with torch.no_grad():
        r0 = _old_score(predictor, reward, hist, knots0.unsqueeze(0), state_norm, noise)[0].item()
    deltas = (sigma * torch.randn(n, *knots0.shape)).clamp(-max_delta, max_delta)
    candidates = torch.cat([knots0.unsqueeze(0), (knots0.unsqueeze(0) + deltas).clamp(-1.0, 1.0)], dim=0)
    with torch.no_grad():
        rewards = _old_score(predictor, reward, hist, candidates, state_norm, noise)
    best = int(rewards.argmax().item())
    r1 = rewards[best].item()
    accepted = best != 0 and r1 > rewards[0].item() + accept_margin
    if accepted:
        deltas_env = mapper.model_to_env_action(candidates[best]) - mapper.model_to_env_action(knots0)
        return _apply_knot_deltas(chunk_env, KNOTS, deltas_env, 0.0, 512.0), r0, r1, True
    return chunk_env, r0, r1, False


def _setup(tiny_predictor):
    s = NormStat(mean=np.array([256.0, 256.0]), std=np.array([100.0, 100.0]),
                 min=np.array([0.0, 0.0]), max=np.array([512.0, 512.0]))
    mapper = ActionSpaceMapper(s, s, torch.device("cpu"))
    g = torch.Generator().manual_seed(5)
    hist = tiny_predictor.encode_history(torch.rand(1, 5, 224, 224, 3, generator=g) * 2 - 1)
    chunk = 200.0 + 100.0 * torch.rand(16, 2, generator=g)
    state = torch.tensor([240.0, 260.0])
    dreamer = Dreamer(tiny_predictor, _Reward(), denoise_steps=2, autocast_dtype=None)
    noise_shape = (1, *dreamer._noise_shape)
    return mapper, hist, chunk, state, dreamer, noise_shape


def test_legacy_gradient_matches_pre_review(tiny_predictor):
    mapper, hist, chunk, state, dreamer, noise_shape = _setup(tiny_predictor)
    torch.manual_seed(11)
    old = _old_refine_gradient(tiny_predictor, _Reward(), chunk, mapper, hist, state, noise_shape,
                               theta=1e9, K=4, lr=0.02, max_delta=0.06, accept_margin=-1e9)
    torch.manual_seed(11)
    cfg = RefineConfig.legacy(theta=1e9, trigger="absolute", K=4, lr=0.02, max_delta=0.06,
                              accept_margin=-1e9)
    new_chunk, stats = refine("refine", chunk, dreamer, mapper, hist, state, legacy_layout(KNOTS), cfg)
    assert old[3] and stats.accepted
    assert torch.equal(old[0], new_chunk)
    assert old[1] == stats.r_before and old[2] == stats.r_after


def test_legacy_best_of_n_matches_pre_review(tiny_predictor):
    mapper, hist, chunk, state, dreamer, noise_shape = _setup(tiny_predictor)
    torch.manual_seed(12)
    old = _old_best_of_n(tiny_predictor, _Reward(), chunk, mapper, hist, state, noise_shape,
                         theta=1e9, n=6, sigma=0.05, max_delta=0.06, accept_margin=-1e9)
    after_old = torch.randn(4)
    torch.manual_seed(12)
    cfg = RefineConfig.legacy(theta=1e9, trigger="absolute", n_candidates=6, sigma=0.05,
                              max_delta=0.06, accept_margin=-1e9)
    new_chunk, stats = refine("best_of_n", chunk, dreamer, mapper, hist, state, legacy_layout(KNOTS), cfg)
    after_new = torch.randn(4)
    assert torch.equal(old[0], new_chunk)
    assert old[1] == stats.r_before and old[2] == stats.r_after and old[3] == stats.accepted
    assert torch.equal(after_old, after_new)  # same RNG consumption
