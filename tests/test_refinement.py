"""Knot window, step rule (trust region, best iterate), fresh-noise acceptance,
and the refine() conditions, with a stub dreamer and with a tiny real predictor."""

import dataclasses

import numpy as np
import pytest
import torch

from data.utils import NormStat
from reward.base import RewardContext
from scripts.refinement import (
    ActionSpaceMapper,
    Dreamer,
    KnotLayout,
    RefineConfig,
    accept_decision,
    fresh_noise_compare,
    gradient_ascent,
    layout_from_config,
    project_knots,
    refine,
)
from tests.conftest import tiny_config

LEGACY = KnotLayout(chunk_start=1, action_offsets=[0, 3, 6, 9, 12],
                    future_offsets=[0, 3, 6, 9, 12], n_exec=8)
V2 = KnotLayout(chunk_start=1, action_offsets=[0, 3, 6, 9, 12],
                future_offsets=[3, 6, 9, 12, 15], n_exec=8)


# ---------------------------------------------------------------- layout


def test_knot_indices_and_window():
    assert LEGACY.knot_indices == [1, 4, 7, 10, 13]
    assert LEGACY.window_mask("executed").tolist() == [True, True, True, False, False]
    assert LEGACY.window_mask("all").all()
    assert LEGACY.executed_slice() == slice(1, 9)


def test_reward_frames():
    assert LEGACY.reward_frame_indices("last") == [4]
    assert LEGACY.reward_frame_indices("last", 2) == [3, 4]
    assert LEGACY.reward_frame_indices("end_of_executed") == [3]  # t+9, first frame after t+8
    assert LEGACY.reward_frame_indices("mean_executed") == [1, 2, 3]
    assert V2.reward_frame_indices("end_of_executed") == [2]  # t+9 in the shifted layout
    assert V2.reward_frame_indices("mean_executed") == [0, 1, 2]


def test_layout_from_config_checks_cli():
    cfg = tiny_config()
    lay = layout_from_config(cfg, n_obs_steps=2, n_action_steps=8, policy_horizon=16)
    assert lay.knot_indices == [1, 4, 7, 10, 13]
    with pytest.raises(ValueError):
        layout_from_config(cfg, 2, 8, num_knots=4)
    with pytest.raises(ValueError):
        layout_from_config(cfg, 2, 8, horizon_skip=5)
    with pytest.raises(ValueError):
        layout_from_config(cfg, 2, 8, policy_horizon=12)


# ---------------------------------------------------------------- stub dreamer


class _StubReward:
    differentiable = True
    needs_pixels = False

    def __init__(self, target):
        self.target = target

    def score(self, dream_latents, ctx, dream_frames=None):
        # mean over the requested frames of -(mean latent - target)^2
        frames = dream_latents[:, ctx.frame_indices]
        return (-(frames.float().mean(dim=(-1, -2)) - self.target) ** 2).mean(-1)

    def encode_current(self, frame):
        return torch.zeros(4, 2)


class StubDreamer:
    """Latent of frame k = weighted knots + noise; reward peaks at `target`."""

    def __init__(self, target=0.5, noise_scale=0.0, h=5):
        self.reward = _StubReward(target)
        self.context = RewardContext()
        self.noise_scale = noise_scale
        self.h = h
        self.reward_frame_indices = [3]
        self.w = torch.linspace(0.2, 1.0, h)

    def sample_noise(self, n=1):
        return torch.randn(n, self.h, 4, 2)

    def dream(self, hist, actions, state, noise, use_grad=False):
        ctx = torch.enable_grad() if use_grad else torch.no_grad()
        with ctx:
            b = actions.shape[0]
            # frame k depends on knots 0..k (causal running mean)
            run = actions.mean(-1).cumsum(1) / torch.arange(1, self.h + 1)
            lat = (run * self.w)[:, :, None, None].expand(b, self.h, 4, 2)
            return lat + self.noise_scale * noise.expand(b, -1, -1, -1)

    def set_context(self, ctx=None, **updates):
        base = ctx if ctx is not None else self.context
        self.context = dataclasses.replace(base, **updates) if updates else base

    def score_latents(self, dreamed, frame_indices=None):
        idx = self.reward_frame_indices if frame_indices is None else frame_indices
        return self.reward.score(dreamed, self.context.with_frames(idx))

    def score(self, hist, actions, state, noise, use_grad=False):
        return self.score_latents(self.dream(hist, actions, state, noise, use_grad))


def _mapper():
    s = NormStat(mean=np.array([256.0, 256.0]), std=np.array([100.0, 100.0]),
                 min=np.array([0.0, 0.0]), max=np.array([512.0, 512.0]))
    return ActionSpaceMapper(s, s, torch.device("cpu"))


def test_project_knots():
    k0 = torch.zeros(5, 2)
    mask = torch.tensor([True, True, False, True, False])
    out = project_knots(torch.full((5, 2), 0.5), k0, 0.06, mask)
    assert torch.allclose(out[mask], torch.full((3, 2), 0.06))
    assert torch.equal(out[~mask], k0[~mask])


def test_sgd_normalized_trust_region_and_best_iterate():
    d = StubDreamer(target=0.5)
    k0 = torch.zeros(5, 2)
    mask = LEGACY.window_mask("executed")
    cfg = RefineConfig(optimizer="sgd_normalized", K=20, lr=0.05, max_delta=0.06)
    best, r_best, gnorms, it = gradient_ascent(d, None, k0, None, d.sample_noise(), mask, cfg)
    assert (best - k0).abs().max() <= 0.06 + 1e-6
    assert torch.equal(best[~mask], k0[~mask])
    assert r_best >= d.score(None, k0[None], None, d.sample_noise())[0].item()
    assert len(gnorms) >= 1 and it > 0


def test_best_iterate_is_start_when_already_optimal():
    d = StubDreamer(target=0.0)  # reward maximal at zero knots
    k0 = torch.zeros(5, 2)
    cfg = RefineConfig(optimizer="sgd_normalized", K=5, lr=0.05)
    best, _, gnorms, it = gradient_ascent(d, None, k0, None, d.sample_noise(), torch.ones(5, dtype=torch.bool), cfg)
    assert it == 0 and torch.equal(best, k0)


def test_fresh_noise_compare_and_accept():
    torch.manual_seed(0)
    d = StubDreamer(target=0.5, noise_scale=0.05)
    k0 = torch.zeros(5, 2)
    k1 = torch.full((5, 2), 0.06)
    ra, rb, diff, se = fresh_noise_compare(d, None, None, k0, k1, n_draws=8)
    assert rb > ra and diff == pytest.approx(rb - ra, abs=1e-6)
    assert se >= 0
    assert accept_decision(0.2, 0.05, margin=0.09, se_mult=2.0)
    assert not accept_decision(0.2, 0.15, margin=0.09, se_mult=2.0)  # within 2 SE
    assert not accept_decision(0.05, 0.0, margin=0.09, se_mult=2.0)  # below margin


def _chunk():
    return torch.full((16, 2), 256.0)


def _run(condition, cfg, **kw):
    torch.manual_seed(0)
    d = StubDreamer(target=0.5)
    return refine(condition, _chunk(), d, _mapper(), None, torch.tensor([256.0, 256.0]),
                  LEGACY, cfg, **kw)


def test_refine_accepts_and_only_moves_executed_window():
    cfg = RefineConfig(trigger="absolute", theta=10.0, accept_margin=0.0, accept_se_mult=0.0,
                       K=10, lr=0.05)
    refined, stats = _run("refine", cfg)
    assert stats.triggered and stats.accepted
    delta = (refined - _chunk()).abs()
    # knots 10 and 13 are frozen: chunk index 13 onward unchanged
    assert delta[13:].max() == 0
    assert stats.exec_delta_norm > 0
    assert stats.r_after_insample is not None and stats.r_before_fresh is not None


def test_null_refine_never_accepts():
    cfg = RefineConfig(trigger="absolute", theta=10.0, accept_margin=-1.0, accept_se_mult=0.0)
    refined, stats = _run("null_refine", cfg)
    assert stats.triggered and not stats.accepted
    assert torch.equal(refined, _chunk())


def test_not_triggered_returns_chunk():
    cfg = RefineConfig(trigger="absolute", theta=-10.0)
    refined, stats = _run("refine", cfg)
    assert not stats.triggered and torch.equal(refined, _chunk())


def test_dream_gap_veto():
    cfg = RefineConfig(trigger="absolute", theta=10.0, max_dream_gap=1e-6)
    refined, stats = _run("refine", cfg, current_latent=torch.full((4, 2), 5.0))
    assert stats.vetoed and not stats.triggered and torch.equal(refined, _chunk())


def test_random_perturb_magnitude_and_probability():
    cfg = RefineConfig(trigger="absolute", theta=10.0, random_accept_prob=1.0, max_delta=0.06)
    refined, stats = _run("random_perturb", cfg)
    kd = torch.tensor(stats.knot_deltas)
    assert torch.allclose(kd[:3].abs(), torch.full((3, 2), 0.06), atol=1e-6)
    assert kd[3:].abs().max() == 0
    assert stats.accepted
    cfg0 = RefineConfig(trigger="absolute", theta=10.0, random_accept_prob=0.0)
    _, stats0 = _run("random_perturb", cfg0)
    assert not stats0.accepted


def test_policy_candidates_and_oracle():
    cands = [torch.full((16, 2), 300.0), torch.full((16, 2), 200.0)]
    cfg = RefineConfig(trigger="absolute", theta=10.0, accept_noise_draws=0, accept_margin=-1.0, n_candidates=2)
    _, s = _run("policy_best_of_n", cfg, sample_policy_chunks=lambda n: cands[:n])
    assert s.candidate_index in (0, 1, 2)
    refined, s = _run("oracle_best_of_n", cfg, sample_policy_chunks=lambda n: cands[:n],
                      oracle_scores=lambda chunks: [0.1, 0.2, 0.9])
    assert s.candidate_index == 2 and s.accepted and torch.equal(refined, cands[1])
    refined, s = _run("resample", cfg, sample_policy_chunks=lambda n: cands[:n])
    assert s.accepted and torch.equal(refined, cands[0])


def test_legacy_config_runs_adam_on_all_knots():
    cfg = RefineConfig.legacy(trigger="absolute", theta=10.0, accept_margin=0.0, K=3, lr=0.02)
    refined, stats = _run("refine", cfg, r_now_real=0.0)
    assert stats.r_now_source == "real" and stats.r_before_fresh is None
    assert stats.r_after == stats.r_after_insample


# ---------------------------------------------------------------- real tiny predictor


class _CalibratedReward:
    """Has LatentReward's `calibrated` API, so Dreamer wraps it with the adapter."""

    def calibrated(self, latents):
        return latents.float().mean(dim=(-1, -2))


def test_refine_end_to_end_with_tiny_predictor(tiny_predictor):
    torch.manual_seed(0)
    dreamer = Dreamer(tiny_predictor, _CalibratedReward(), denoise_steps=2, autocast_dtype=None,
                      reward_frame_indices=LEGACY.reward_frame_indices("end_of_executed"))
    hist = tiny_predictor.encode_history(torch.rand(1, 5, 224, 224, 3) * 2 - 1)
    cfg = RefineConfig(trigger="absolute", theta=1e9, K=2, accept_noise_draws=2,
                       accept_margin=-1e9, accept_se_mult=-1e9)
    refined, stats = refine("refine", _chunk(), dreamer, _mapper(), hist,
                            torch.tensor([256.0, 256.0]), LEGACY, cfg)
    assert stats.triggered and len(stats.grad_norms) >= 1
    assert all(np.isfinite(stats.grad_norms))
    assert refined.shape == _chunk().shape
