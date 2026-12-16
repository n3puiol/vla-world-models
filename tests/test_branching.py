"""Branching harness: ranking metrics, bootstrap CIs, anchor splits, the
generic brancher logic (toy env), and the harness end to end with a stub env,
a stub policy and the tiny predictor. Real gym-pusht tests are skipped when
gym_pusht is not installed."""

import json

import numpy as np
import pytest
import torch

from data.utils import NormStat
from envs.branching import (
    BatchPolicy,
    Brancher,
    BranchRecord,
    SimBrancher,
    outcome_value,
    split_by_seed,
    steps_value,
)
from reward import metrics as M
from reward.base import GlobalLatentReward
from scripts.branching_validation import (
    CORE_SOURCES,
    HarnessConfig,
    WorldModel,
    bad_chunks,
    evaluate,
    generate,
    load_rows,
    sample_anchors,
)
from scripts.refinement import ActionSpaceMapper, layout_from_config
from tests.conftest import tiny_config

# ---------------------------------------------------------------- metrics


def test_correlations_perfect_reversed_and_ties():
    x = np.arange(6.0)
    assert M.spearman(x, x * 2 + 1) == pytest.approx(1.0)
    assert M.kendall(x, x**3) == pytest.approx(1.0)
    assert M.spearman(x, -x) == pytest.approx(-1.0)
    assert M.kendall(x, -x) == pytest.approx(-1.0)
    assert np.isnan(M.spearman(np.ones(6), x))  # constant scores: undefined
    assert np.isnan(M.kendall(x, np.zeros(6)))
    # ties use average ranks / tau-b
    s, g = [1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]
    assert M.spearman(s, g) == pytest.approx(0.9486833, abs=1e-6)
    assert M.kendall(s, g) == pytest.approx(0.9128709, abs=1e-6)


def test_within_anchor_corr_groups():
    scores = np.array([1, 2, 3, 3, 2, 1, 5, 5, 5], dtype=float)
    truth = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3], dtype=float)
    groups = np.array([7, 7, 7, 3, 3, 3, 9, 9, 9])
    rho = M.within_anchor_corr(scores, truth, groups)
    assert rho[0] == pytest.approx(1.0) and rho[1] == pytest.approx(-1.0) and np.isnan(rho[2])


def test_pairwise_counts():
    g = np.array([0.0, 0.01, 0.1, 0.5])
    c, p = M.pairwise_counts(g, g)
    assert p.sum() == 6 and c.sum() == 6  # perfect
    c, p = M.pairwise_counts(-g, g)
    assert p.sum() == 6 and c.sum() == 0  # reversed
    c, p = M.pairwise_counts(np.zeros(4), g)
    assert c.sum() == pytest.approx(3.0)  # score ties earn half credit
    c, p = M.pairwise_counts(np.arange(3.0), np.array([0.2, 0.2, 0.5]))
    assert p.sum() == 2  # the truth tie has no correct order and is skipped
    # bins [0, .02) [.02, .05) [.05, .1) [.1, .2) [.2, 1]: gaps 0.01, 0.09, 0.1, then 0.4, 0.49, 0.5
    _, p = M.pairwise_counts(g, g)
    assert p.tolist() == [1, 0, 1, 1, 3]


def test_top1():
    g = np.array([0.3, 0.1, 0.9, 0.5])
    t = M.top1(g, g)
    assert t["regret"] == 0 and t["beats_default"] == 1.0 and t["gain_vs_default"] == pytest.approx(0.6)
    t = M.top1(-g, g)
    assert t["regret"] == pytest.approx(0.8) and t["beats_default"] == 0.0
    assert t["regret_default"] == pytest.approx(0.6) and t["regret_random"] == pytest.approx(0.9 - g.mean())
    t = M.top1(np.zeros(4), g)  # all tied: expected value of the tied set
    assert t["regret"] == pytest.approx(t["regret_random"])
    # tied selection: average the per-candidate credits (0.5 self-tie, 0 worse, 1 better)
    t = M.top1(np.zeros(3), np.array([0.2, 0.1, 0.9]))
    assert t["beats_default"] == pytest.approx(0.5)


def test_auroc_and_noise_fraction():
    assert M.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert M.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert M.auroc([0.5] * 4, [0, 1, 0, 1]) == 0.5
    assert np.isnan(M.auroc([1, 2], [1, 1]))
    clean = np.repeat(np.arange(8.0)[:, None], 4, axis=1)
    assert M.noise_variance_fraction(clean) == 0.0
    noisy = np.random.default_rng(0).normal(size=(64, 64))
    assert M.noise_variance_fraction(noisy) == pytest.approx(1.0, abs=0.05)


def test_gain_agreement():
    p = np.array([0.1, 0.2, -0.1, 0.3])
    a = M.gain_agreement(p, 2 * p)
    assert a["slope"] == pytest.approx(2.0) and a["corr"] == pytest.approx(1.0) and a["sign_agreement"] == 1.0


def test_bootstrap_ci_coverage():
    """A 95% percentile CI over anchors should cover the true mean ~95% of the time."""
    rng = np.random.default_rng(1)
    hits = 0
    trials = 200
    for i in range(trials):
        ci = M.bootstrap_mean(rng.normal(0.3, 1.0, size=60), n_boot=400, seed=i)
        hits += ci["lo"] <= 0.3 <= ci["hi"]
    assert 0.88 <= hits / trials <= 0.99


def test_bootstrap_ratio_and_nan_handling():
    num, den = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 4.0])
    r = M.bootstrap_ratio(num, den, n_boot=200)
    assert r["mean"] == pytest.approx(6 / 8) and r["lo"] <= r["mean"] <= r["hi"] and r["pairs"] == 8
    r = M.bootstrap_mean([np.nan, 1.0, 1.0])
    assert r["n"] == 2 and r["mean"] == 1.0


# ---------------------------------------------------------------- splits and outcomes


def test_split_by_seed_disjoint_and_sized():
    seeds = list(range(9400, 9500)) * 3  # anchors repeat seeds
    s = split_by_seed(seeds)
    assert set(s) == set(range(9400, 9500))
    counts = {k: sum(v == k for v in s.values()) for k in ("train", "val", "test")}
    assert counts == {"train": 70, "val": 15, "test": 15}
    assert s == split_by_seed(list(reversed(seeds)))  # order independent
    assert split_by_seed(seeds, salt=1) != s
    small = split_by_seed([1, 2, 3])
    assert sorted(small.values()) == ["test", "train", "val"]


def test_outcome_value_orders_success_speed_and_progress():
    h = 100
    fast, slow = outcome_value(True, 10, 1.0, h), outcome_value(True, 90, 1.0, h)
    good_fail, bad_fail = outcome_value(False, None, 0.9, h), outcome_value(False, None, 0.2, h)
    assert fast > slow > good_fail > bad_fail >= 0.0
    assert steps_value(True, 25, h) == 0.75 and steps_value(False, None, h) == 0.0


def test_branch_record_row_roundtrip():
    rec = BranchRecord(anchor_id=3, seed=9401, t=16, candidate_id=2, source="perturb",
                       chunk=np.arange(32.0).reshape(16, 2), real_latents=np.ones((5, 4, 2)),
                       dream_latents=np.ones((2, 5, 4, 2)), G_short=0.4, G_out=0.6, success=0.5,
                       real_dense=[0.1, 0.2], latent_file="latents/anchor_00003.npz", latent_index=2)
    row = rec.to_row()
    assert "real_latents" not in row and row["task"] == ""
    lat = {"real_latents": np.zeros((3, 5, 4, 2)), "dream_latents": np.zeros((3, 2, 5, 4, 2))}
    back = BranchRecord.from_row(row, lat)
    assert back.task is None and back.real_latents.shape == (5, 4, 2) and back.dream_latents.shape == (2, 5, 4, 2)
    np.testing.assert_allclose(back.chunk, rec.chunk)


# ---------------------------------------------------------------- toy env and stub policy


class ToyBrancher(SimBrancher):
    """Deterministic 2D pusher: the agent moves halfway to its target each
    step and drags the block when touching it; dense truth = closeness of the
    block to the goal."""

    GOAL = np.array([300.0, 300.0])
    PROBE_KINDS = ("block_on_goal", "agent_over_goal", "both_away")

    def _new_env(self):
        return {}

    def _obs(self, env):
        frame = np.zeros((96, 96, 3), dtype=np.uint8)
        for ch, p in ((2, self.GOAL), (1, env["block"]), (0, env["agent"])):
            x, y = np.clip((p / 512 * 96).astype(int), 3, 92)
            frame[y - 3:y + 4, x - 3:x + 4, ch] = 255
        return {"pixels": frame, "agent_pos": env["agent"].copy(), "block_pos": env["block"].copy()}

    def _reset(self, env, seed):
        rs = np.random.RandomState(seed)
        env["agent"] = rs.uniform(100, 400, 2)
        env["block"] = rs.uniform(180, 330, 2)
        return self._obs(env)

    def _dense(self, env):
        return float(np.clip(1 - np.linalg.norm(env["block"] - self.GOAL) / 150, 0, 1))

    def _step(self, env, action, render):
        old = env["agent"].copy()
        env["agent"] = old + 0.5 * (np.clip(action, 0, 512) - old)
        if np.linalg.norm(env["agent"] - env["block"]) < 40:
            env["block"] = env["block"] + (env["agent"] - old)
        d = self._dense(env)
        return (self._obs(env) if render else None), d, d > 0.95

    def _state(self, env):
        return np.concatenate([env["agent"], env["block"]])

    def probe_states(self, n_per_kind, rng):
        env = {}
        out = []
        for kind in self.PROBE_KINDS:
            for _ in range(n_per_kind):
                far = self.GOAL - rng.uniform(150, 200, 2)
                env["agent"] = self.GOAL + rng.normal(0, 5, 2) if kind == "agent_over_goal" else far
                env["block"] = self.GOAL + rng.normal(0, 5, 2) if kind == "block_on_goal" else far + 80
                out.append({"kind": kind, "state": self._state(env), "frame": self._obs(env)["pixels"],
                            "dense": self._dense(env)})
        return out


class StubPolicy:
    """Pushes the block toward the goal from behind; noise_std > 0 makes samples differ."""

    n_obs_steps, n_action_steps, horizon, chunk_start = 2, 8, 16, 1

    def __init__(self, noise_std=6.0):
        self.noise_std = noise_std

    def reset(self, batch_size, seed):
        self.rng = np.random.default_rng(seed)
        self.hist = []

    def observe(self, obs):
        self.hist = (self.hist + [obs])[-self.n_obs_steps:]

    def sample_chunks(self, n=1, rows=None):
        last = self.hist[-1]
        rows = np.arange(len(last["agent_pos"])) if rows is None else np.asarray(rows)
        out = np.zeros((len(rows), n, self.horizon, 2))
        for j, r in enumerate(rows):
            pos, block = last["agent_pos"][r], last["block_pos"][r]
            d = ToyBrancher.GOAL - block
            d = d / (np.linalg.norm(d) + 1e-6)
            behind = block - 30 * d
            way = behind if np.linalg.norm(pos - behind) > 15 else block + 60 * d
            path = pos + np.linspace(0, 1, self.horizon)[:, None] * (way - pos)
            out[j] = path[None] + self.noise_std * self.rng.normal(size=(n, self.horizon, 2))
        return np.clip(out, 0, 512)


def test_protocols_are_satisfied():
    assert isinstance(ToyBrancher(), Brancher)
    assert isinstance(StubPolicy(), BatchPolicy)


def test_snapshot_history_is_the_last_frames():
    """The history ends at t and starts at t - history_len + 1 (the reset frame
    only while t < history_len)."""
    b = ToyBrancher(history_len=4)
    prefix = np.random.default_rng(0).uniform(150, 350, size=(10, 2))
    every = [b.snapshot(3, prefix[:k]).obs["pixels"] for k in range(11)]  # frame after k actions
    np.testing.assert_array_equal(b.snapshot(3, prefix).frames, np.stack(every[7:11]))
    np.testing.assert_array_equal(b.snapshot(3, prefix[:4]).frames, np.stack(every[1:5]))
    np.testing.assert_array_equal(b.snapshot(3, prefix[:3]).frames, np.stack(every[0:4]))


def test_snapshot_replay_is_checked():
    b = ToyBrancher(history_len=4)
    prefix = np.full((6, 2), 250.0)
    snap = b.snapshot(3, prefix)
    assert snap.t == 6 and len(snap.obs_history) == 4 and snap.frames.shape == (4, 96, 96, 3)
    assert len(b.snapshot(3, prefix[:1]).obs_history) == 2  # reset frame + one step
    b.snapshot(3, prefix, live_state=snap.state)  # same state: accepted
    with pytest.raises(AssertionError):
        b.snapshot(3, prefix, live_state=snap.state + 1.0)
    bad = snap.__class__(**{**snap.__dict__, "state": snap.state + 1.0})
    with pytest.raises(AssertionError):
        b.rollout(bad, np.zeros((2, 2)))


def test_rollout_branch_and_success_padding():
    b = ToyBrancher(history_len=4)
    snap = b.snapshot(5, np.zeros((0, 2)))
    env = {}
    b._reset(env, 5)
    goal_push = np.repeat(env["block"][None], 12, axis=0)
    ro = b.rollout(snap, goal_push, branch_after=8)
    assert ro.frames.shape == (12, 96, 96, 3) and ro.dense.shape == (12,)
    assert ro.branch.t == 8 and len(ro.branch.obs_history) == 4
    again = b.rollout(snap, goal_push, branch_after=8)
    np.testing.assert_array_equal(ro.frames, again.frames)
    # continuing the branch with its own actions matches the longer rollout
    tail = b.rollout(ro.branch, goal_push[8:])
    np.testing.assert_allclose(tail.dense, ro.dense[8:])

    # success stops the env; later entries repeat the terminal values
    b.GOAL = env["block"].copy()  # block already on the goal after one step
    ro = b.rollout(snap, np.repeat(snap.obs["agent_pos"][None], 5, axis=0), branch_after=3)
    assert ro.success_step == 1 and ro.branch.done and ro.branch.t == 1
    assert np.all(ro.dense == ro.dense[0])


def test_batched_continuation_matches_single_runs():
    b = ToyBrancher(history_len=4)
    pol = StubPolicy(noise_std=0.0)  # deterministic: batching must not change results
    snaps = [b.snapshot(s, np.full((k, 2), 200.0)) for s, k in ((1, 0), (2, 3), (3, 9))]
    batched = b.run_policy(snaps, pol, 30, seed=0, record=True)
    for s, tr in zip(snaps, batched, strict=True):
        single = b.run_policy([s], pol, 30, seed=0)[0]
        np.testing.assert_allclose(tr.actions, single.actions)
        np.testing.assert_allclose(tr.dense, single.dense)
        assert sorted(tr.chunks) == list(range(0, len(tr.actions), 8))
        out = b.continue_with_policy(s, pol, 30)
        assert out.success == tr.success and out.steps_run == len(tr.actions)


def test_bad_chunks():
    default = np.array([[110.0, 100.0], [120.0, 100.0]])
    bad = bad_chunks(default, np.array([100.0, 100.0]), 0.0, 512.0)
    np.testing.assert_allclose(bad["hold"], [[100, 100], [100, 100]])
    np.testing.assert_allclose(bad["reverse"], [[90, 100], [80, 100]])


# ---------------------------------------------------------------- end to end


class _MeanCalibrated:
    def calibrated(self, latents):
        return latents.float().mean(dim=(-1, -2))


def _world_model(tiny_predictor):
    s = NormStat(mean=np.array([256.0, 256.0]), std=np.array([100.0, 100.0]),
                 min=np.array([0.0, 0.0]), max=np.array([512.0, 512.0]))
    mapper = ActionSpaceMapper(s, s, torch.device("cpu"))
    layout = layout_from_config(tiny_config(), 2, 8, policy_horizon=16)
    return WorldModel(tiny_predictor, mapper, layout, denoise_steps=2, autocast_dtype=None)


def test_harness_end_to_end(tiny_predictor, tmp_path):
    cfg = HarnessConfig(seed_base=0, num_episodes=6, num_anchors=6, n_policy=3, n_perturb=2,
                        continuations=2, noise_draws=2, max_steps=40, sweep_extra=4, episode_batch=3,
                        denoise_steps=2)
    wm = _world_model(tiny_predictor)
    brancher, policy = ToyBrancher(history_len=16), StubPolicy()
    logs = []
    out = generate(cfg, brancher, policy, wm, tmp_path / "ds", log=logs.append)

    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_anchors"] == 6 and meta["anchors_per_phase"] == {"early": 2, "middle": 2, "late": 2}
    rows = load_rows(out)
    assert (out / "candidates.parquet").exists()
    for col in ("anchor_id", "seed", "t", "candidate_id", "source", "chunk", "G_short", "G_out",
                "success", "task", "split", "G_short_h12", "latent_file", "latent_index"):
        assert col in rows.columns
    # splits are disjoint by seed
    per_seed = rows.groupby("seed")["split"].nunique()
    assert (per_seed == 1).all()
    # 8 core candidates per anchor in a fixed order, sweep extras only on test anchors
    for _aid, g in rows.groupby("anchor_id"):
        g = g.sort_values("candidate_id")
        core = g[g["source"].isin(CORE_SOURCES)]["source"].tolist()
        assert core == ["policy_default"] + ["policy"] * 3 + ["perturb"] * 2 + ["hold", "reverse"]
        n_sweep = (g["source"] == "policy_sweep").sum()
        assert n_sweep == (4 if g["split"].iloc[0] == "test" else 0)
        z = np.load(out / g["latent_file"].iloc[0])
        n = len(g)
        assert z["real_latents"].shape[:2] == (n, 5) and z["dream_latents"].shape[:3] == (n, 2, 5)
        assert z["real_frames"].shape == (n, 5, 96, 96, 3) and z["history_latents"].shape[0] == 5
        assert z["first_frame"].shape == (96, 96, 3) and z["history_frames"].shape[1:] == (96, 96, 3)
        assert np.all((g["G_out"] >= 0) & (g["G_out"] <= 1))
        # per-continuation outputs: G_out is their mean, dense_long is [M, K]
        runs = np.stack([np.asarray(r) for r in g["G_out_runs"]])
        assert runs.shape == (n, 2)
        np.testing.assert_allclose(runs.mean(1), g["G_out"].to_numpy())
        np.testing.assert_allclose(np.stack([np.asarray(r) for r in g["success_runs"]]).mean(1),
                                   g["success"].to_numpy())
        dl = np.stack([np.stack([np.asarray(x) for x in r]) for r in g["dense_long"]])
        assert dl.shape == (n, 2, len(cfg.long_offsets))
        # the default chunk replays the baseline episode: its G_short is the episode's coverage
        ep = np.load(out / "episodes" / f"ep_{g['seed'].iloc[0]}.npz")
        t = int(g["t"].iloc[0])
        if t + 8 <= len(ep["dense"]):
            assert g["G_short"].iloc[0] == pytest.approx(ep["dense"][t + 7])
    # the long-horizon ceiling report runs on the per-continuation columns
    from scripts.long_horizon_ceiling import ceiling
    res = ceiling(out, n_boot=50)
    assert res["n_anchors"] == 6 and res["continuations"] == 2
    assert [r["offset"] for r in res["long"]] == list(cfg.long_offsets)
    # the per-anchor dream batch matches dreaming the default chunk alone (common noise per draw)
    first = rows[rows["anchor_id"] == 0]
    z = np.load(out / first["latent_file"].iloc[0])
    torch.manual_seed(int(z["noise_seed"]))
    noise = wm.dreamer.sample_noise(2)
    alone = wm.dream(torch.as_tensor(z["history_latents"])[None], torch.as_tensor(z["knots"][:1]),
                     wm.state_norm(z["agent_pos"]), noise)
    np.testing.assert_allclose(alone[0].numpy(), z["dream_latents"][0], atol=1e-4)

    # resume: a second call skips finished anchors
    n_logs = len(logs)
    generate(cfg, brancher, policy, wm, out, log=logs.append)
    assert not any(m.startswith("[branch]") for m in logs[n_logs:])
    # ... but refuses to reuse anchors made with other settings or another policy
    import dataclasses as dc

    with pytest.raises(ValueError, match="noise_draws"):
        generate(dc.replace(cfg, noise_draws=3), brancher, policy, wm, out, stage="branch", log=logs.append)
    with pytest.raises(ValueError, match="policy_id"):
        generate(cfg, brancher, policy, wm, out, stage="branch", fingerprint_extra={"policy_id": "other"},
                 log=logs.append)
    # evaluate refuses a world model with other dream settings
    other = WorldModel(tiny_predictor, wm.mapper, wm.layout, denoise_steps=3, autocast_dtype=None)
    with pytest.raises(ValueError, match="denoise_steps"):
        evaluate(out, GlobalLatentReward(_MeanCalibrated(), tiny_predictor), "x", other, n_boot=10)

    reward = GlobalLatentReward(_MeanCalibrated(), tiny_predictor)

    # pixel judges get the real prefix and real future frames through the context
    seen = {}
    calls = []

    class _PixelJudge:
        differentiable, needs_pixels = False, True

        def score(self, dream_latents, ctx, dream_frames=None):
            seen.setdefault("prefix", ctx.prefix_frames)
            seen.setdefault("frames", dream_frames)
            calls.append((ctx.prefix_frames, dream_frames))
            return dream_frames.float().mean(dim=(1, 2, 3, 4))

        def encode_current(self, frame):
            raise NotImplementedError

    from scripts.branching_validation import load_latents, score_anchor

    g = rows[rows["anchor_id"] == 0]
    score_anchor(_PixelJudge(), g, load_latents(out, 0), [2], wm, "cpu")
    assert seen["prefix"].dtype == torch.uint8 and seen["prefix"].shape[1:] == (96, 96, 3)
    assert seen["frames"].shape == (len(g), 5, 96, 96, 3)
    # the reconstruction control gets the once-decoded real latents, not a second decode
    z0 = load_latents(out, 0)
    once = wm.dreamer.decode(torch.as_tensor(z0["real_latents"][g.sort_values("candidate_id")["latent_index"]]))
    assert any(f is not None and f.shape == once.shape and torch.equal(f, once) for _, f in calls)
    # T0 is restricted to the split's seeds and gives pixel rewards the real first / final frames
    calls.clear()
    rep_px = evaluate(out, _PixelJudge(), "pixel_judge", wm, split="test", n_boot=10, n_subsets=2,
                      sweep_ns=(2,), log=logs.append)
    test_seeds = rows[rows["split"] == "test"]["seed"].nunique()
    assert rep_px["T0"]["success_auroc_final_frame"]["n_episodes"] == test_seeds
    t0_calls = [(p, f) for p, f in calls if p is not None and p.shape[0] == 1]
    assert len(t0_calls) == test_seeds and all(f.shape == (1, 5, 96, 96, 3) for _, f in t0_calls)
    for split in ("test", "all"):
        rep = evaluate(out, reward, "global_latent", wm, split=split, n_boot=50, n_subsets=3, sweep_ns=(2, 4, 8),
                       brancher=brancher, policy=policy, gradient_refine=True, K=2, probes=2, log=logs.append)
    assert rep["n_anchors"] == 6
    for key in ("T0", "ceiling", "T1_real", "T2_dream_one_draw", "T2_dream_mean", "T2_extra", "T3_selection",
                "T3_n_sweep", "T3_gradient", "T4_probes"):
        assert key in rep, key
    assert -1 <= rep["T1_real"]["spearman_G_out"]["mean"] <= 1 or np.isnan(rep["T1_real"]["spearman_G_out"]["mean"])
    assert rep["T0"]["static_video"]["static_minus_current"]["mean"] == pytest.approx(0.0, abs=1e-5)
    assert [s["N"] for s in rep["T3_n_sweep"]] == [2, 4, 8]
    assert rep["T3_n_sweep"][2]["n_anchors"] == 1  # only test anchors carry the sweep pool
    assert rep["T3_gradient"]["n_anchors"] == 6
    assert rep["T4_probes"]["block_on_goal"]["true_dense_mean"] > 0.9
    md = (out / "reports" / "global_latent.md").read_text()
    assert "T1 / T2: within-anchor ranking" in md and "N sweep" in md and "T4: hacking probes" in md
    assert chr(0x2014) not in md  # no em dashes in the report


def test_sample_anchors_includes_failures_and_stratifies():
    cfg = HarnessConfig(num_anchors=9)
    eps = [{"seed": s, "success": s % 2 == 0, "length": 300 if s % 2 else 100,
            "chunk_steps": np.arange(0, 300 if s % 2 else 100, 8)} for s in range(6)]
    anchors = sample_anchors(eps, cfg, np.random.default_rng(0), n_exec=8)
    assert len(anchors) == 9
    assert {a.phase for a in anchors} == {"early", "middle", "late"}
    assert any(not a.episode_success for a in anchors) and any(a.episode_success for a in anchors)
    assert all(a.t < a.episode_len for a in anchors)
    # no anchor without a full executed window before the deadline (t = 296 of 300)
    late = [{"seed": 7, "success": False, "length": 300, "chunk_steps": np.array([296])},
            {"seed": 8, "success": False, "length": 300, "chunk_steps": np.array([288])}]
    kept = sample_anchors(late, HarnessConfig(num_anchors=3), np.random.default_rng(0), n_exec=8)
    assert [a.t for a in kept] == [288]
    assert [a.anchor_id for a in anchors] == list(range(9))


# ---------------------------------------------------------------- real PushT (optional)


def test_pusht_brancher_replay_and_probes():
    pytest.importorskip("gym_pusht")
    from envs.branching import PushTBrancher

    b = PushTBrancher(history_len=16)
    rng = np.random.default_rng(0)
    prefix = rng.uniform(100, 400, size=(20, 2))
    snap = b.snapshot(9400, prefix)
    assert snap.obs["pixels"].shape == (96, 96, 3) and len(snap.obs_history) == 16
    acts = rng.uniform(100, 400, size=(12, 2))
    ro1 = b.rollout(snap, acts, branch_after=8)
    ro2 = b.rollout(snap, acts, branch_after=8)
    np.testing.assert_array_equal(ro1.frames, ro2.frames)
    np.testing.assert_allclose(ro1.dense, ro2.dense)
    tail = b.rollout(ro1.branch, acts[8:])
    np.testing.assert_allclose(tail.dense, ro1.dense[8:])
    probes = b.probe_states(3, np.random.default_rng(1))
    dense = {k: np.mean([p["dense"] for p in probes if p["kind"] == k]) for k in b.PROBE_KINDS}
    assert dense["block_on_goal"] > 0.8 and dense["agent_over_goal"] < 0.05 and dense["both_away"] < 0.05


def test_coverage_probe_survives_constant_val_labels(tmp_path):
    """Constant coverage on the val anchors makes R2 undefined; the lambda
    search must still return a probe."""
    import pandas as pd

    from scripts.branching_validation import coverage_probe

    rng = np.random.default_rng(0)
    rows = []
    (tmp_path / "latents").mkdir()
    for aid, split in enumerate(["train", "train", "val"]):
        lat = rng.normal(size=(4, 5, 3, 2)).astype(np.float32)
        dense = lat.mean(axis=(-1, -2)) if split == "train" else np.zeros((4, 5))
        np.savez(tmp_path / "latents" / f"anchor_{aid:05d}.npz", real_latents=lat, real_dense=dense)
        rows += [{"anchor_id": aid, "split": split, "candidate_id": c, "latent_index": c} for c in range(4)]
    predict, info = coverage_probe(tmp_path, pd.DataFrame(rows), [2], log=lambda m: None)
    assert np.isnan(info["val_r2"]) and predict(np.zeros((4, 5, 3, 2), np.float32)).shape == (4,)


def test_long_horizon_anchor_stats():
    from scripts.long_horizon_ceiling import anchor_stats

    rng = np.random.default_rng(0)
    p = np.linspace(0.1, 0.9, 8)  # true outcome per candidate
    g_runs = p[:, None] + 0.01 * rng.standard_normal((8, 4))
    dense = np.stack([p[:, None] + 0.01 * rng.standard_normal((8, 4)),  # tracks the outcome
                      rng.standard_normal((8, 4)),                      # unrelated
                      np.full((8, 4), np.nan)], axis=2)                 # past the episode end
    st = anchor_stats(g_runs, dense, {"G_short": p[::-1].copy()})
    assert st["single"][0] > 0.9 and abs(st["single"][1]) < 0.9 and np.isnan(st["single"][2])
    assert st["half"][0] > 0.9 and st["split_half"] > 0.9
    assert st["G_short"] < -0.9
    np.testing.assert_allclose(st["nan_frac"], [0, 0, 1])

