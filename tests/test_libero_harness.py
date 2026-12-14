"""LIBERO in the branching harness: brancher, pi0.5 adapter, dataset table.

CPU only, no downloads, no LIBERO install: a stub of lerobot's LiberoEnv
runs a robosuite-like stub simulator (hidden controller and gripper state,
BDDL-style goal predicates), and a stub VLA stands in for pi0.5 behind the
real LerobotVLABatchPolicy adapter. The harness output is then read with the
value-head trainer's own loaders, as reward/train_value_head.py does with
configs/reward/libero_head.yaml.
"""

import json

import numpy as np
import pytest
import torch

import models.predictor as predictor_module
from data.utils import NormStat
from envs.branching import BatchPolicy, Brancher, Snapshot
from envs.libero_harness import (
    LerobotVLABatchPolicy,
    LiberoEpisodes,
    LiberoSimBrancher,
    libero_obs,
    quat_to_axisangle,
)
from models.predictor import Predictor
from reward.base import GlobalLatentReward
from reward.train_value_head import _resolve_world_model, resolve_frame_indices
from reward.value_dataset import load_latent, load_tables, split_from_labels, table_split
from scripts.branching_validation import (
    CORE_SOURCES,
    HarnessConfig,
    WorldModel,
    evaluate,
    generate,
    generation_fingerprint,
    load_rows,
)
from scripts.refinement import ActionSpaceMapper, Dreamer, layout_from_config
from tests.conftest import randomize, tiny_config
from tests.test_libero_prereqs import _RobosuiteLike, _StubVideoEncoder

IMG = 32
N_EXEC = 4
CHUNK = 16


# ---------------------------------------------------------------- stub LIBERO


class _Scene(_RobosuiteLike):
    """The prereqs stub simulator with LIBERO's observation keys."""

    def _get_observations(self):
        q = self.sim.data.qpos
        img = np.zeros((IMG, IMG, 3), dtype=np.uint8)
        for ch in range(3):
            x = int(np.clip(8 + 6 * q[ch], 0, IMG - 1))
            img[:IMG // 2, x, ch] = 255  # top half: upside down in the raw render
        wrist = np.full((IMG, IMG, 3), int(np.clip(100 + 50 * q[0], 0, 255)), dtype=np.uint8)
        return {"agentview_image": img, "robot0_eye_in_hand_image": wrist,
                "robot0_eef_pos": q.copy(), "robot0_eef_quat": np.array([0.0, 0.0, np.sin(0.1), np.cos(0.1)]),
                "robot0_gripper_qpos": self.robots[0].gripper.current_action.copy()}


class _Control:
    """LIBERO's ControlEnv: .env is the robosuite env; set_init_state restores qpos/qvel."""

    def __init__(self):
        self.env = _Scene()

    def step(self, action):
        return self.env.step(action)

    def check_success(self):
        return self.env._check_success()

    def set_init_state(self, state):
        self.env.sim.set_state_from_flattened(np.asarray(state, dtype=np.float64))
        self.env.sim.forward()
        return self.env._get_observations()

    def close(self):
        pass


class StubLeRobotLiberoEnv:
    """lerobot 0.7.1 LiberoEnv: init_state_id read on reset (then advanced),
    hard reset, 10 no-op settle steps, success in info, no reset on termination."""

    n_built = 0

    def __init__(self, task_id: int):
        type(self).n_built += 1
        self.task_id = task_id
        self.task_description = f"put object {task_id} in the basket"
        rng = np.random.default_rng(task_id)
        self._init_states = [np.r_[0.0, rng.uniform(-0.5, 0.2, 3), np.zeros(3)] for _ in range(6)]
        self.init_states = True
        self.init_state_id = 0
        self._env = None
        self.closed = False

    def _ensure_env(self):
        if self._env is None:
            self._env = _Control()

    def _format_raw_obs(self, raw):
        return {"pixels": {"image": raw["agentview_image"], "image2": raw["robot0_eye_in_hand_image"]},
                "robot_state": {"eef": {"pos": raw["robot0_eef_pos"], "quat": raw["robot0_eef_quat"]},
                                "gripper": {"qpos": raw["robot0_gripper_qpos"]}}}

    def reset(self, seed=None):
        self._env = _Control()  # hard reset rebuilds the model
        raw = self._env.set_init_state(self._init_states[self.init_state_id % len(self._init_states)])
        self.init_state_id += 1
        for _ in range(10):
            raw, _, _, _ = self._env.step([0, 0, 0, 0, 0, 0, -1])
        return self._format_raw_obs(raw), {"is_success": False}

    def step(self, action):
        self._ensure_env()
        assert np.asarray(action).ndim == 1
        raw, r, _done, _info = self._env.step(action)
        succ = self._env.check_success()
        return self._format_raw_obs(raw), r, succ, False, {"is_success": succ}

    def close(self):
        self.closed = True


def _brancher(task_ids=(0, 1), seed_base=100, offset=1, **kw):
    eps = LiberoEpisodes("libero_stub", list(task_ids), seed_base, init_state_offset=offset, n_init_states=6)
    return LiberoSimBrancher(eps, StubLeRobotLiberoEnv, history_len=16, **kw)


# ---------------------------------------------------------------- stub pi0.5


class _StubVLA:
    """predict_action_chunk(batch, noise=) like pi0.5: pushes eef x and y up,
    with the flow-matching noise as the sample-to-sample variation."""

    class config:  # noqa: N801
        chunk_size = CHUNK
        max_action_dim = 8

    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict_action_chunk(self, batch, noise=None):
        self.calls.append(batch)
        b = batch["observation.state"].shape[0]
        assert len(batch["task"]) == b and batch["observation.images.image"].shape[:2] == (b, 3)
        a = torch.zeros(b, CHUNK, 8)
        x = batch["observation.state"][:, 0:1]
        a[:, :, 0] = torch.where(x < 1.3, 0.8, 0.0)
        a[:, :, 1] = torch.where(x >= 1.0, 0.8, 0.0)
        a[:, :, 6] = 1.0
        return (a + 0.3 * noise)[..., :7]


def _policy(**kw):
    ident = lambda x: x  # noqa: E731
    return LerobotVLABatchPolicy(_StubVLA(), ident, ident, "cpu", n_action_steps=N_EXEC, **kw)


# ---------------------------------------------------------------- units


def test_obs_matches_lerobot_canonical_convention():
    raw = _Scene()._get_observations()
    env = StubLeRobotLiberoEnv(0)
    obs = libero_obs(env._format_raw_obs(raw), "do it")
    np.testing.assert_array_equal(obs["pixels"], raw["agentview_image"][::-1, ::-1])
    np.testing.assert_array_equal(obs["image2"], raw["robot0_eye_in_hand_image"][::-1, ::-1])
    assert obs["agent_pos"].shape == (8,) and obs["agent_pos"].dtype == np.float32
    np.testing.assert_allclose(obs["agent_pos"][3:6], [0, 0, 0.2], atol=1e-6)  # 0.2 rad about z
    assert str(obs["task"]) == "do it"
    np.testing.assert_array_equal(quat_to_axisangle(np.array([0.0, 0.0, 0.0, 1.0])), np.zeros(3))


def test_episode_map_cycles_tasks_then_init_states():
    eps = LiberoEpisodes("s", [3, 7], seed_base=10, init_state_offset=25, n_init_states=50)
    assert [eps.task_id(s) for s in range(10, 14)] == [3, 7, 3, 7]
    assert [eps.init_state_id(s) for s in range(10, 14)] == [25, 25, 26, 26]
    assert eps.init_state_id(10 + 2 * 30) == 5  # wraps
    with pytest.raises(ValueError, match="below seed_base"):
        eps.task_id(9)


def test_protocols_and_pools():
    b = _brancher()
    assert isinstance(b, Brancher) and isinstance(_policy(), BatchPolicy)
    envs = b._envs_for([100, 101, 102, 100])  # tasks 0, 1, 0, 0
    assert len({id(e) for e in envs}) == 4 and [e.task_id for e in envs] == [0, 1, 0, 0]
    capped = _brancher(max_pooled_envs=2)
    capped._envs_for([100, 102])  # two envs of task 0
    first = capped._pools[0][0]
    capped._envs_for([101, 103])  # two of task 1: task 0's envs are closed
    assert first.env.closed and 0 not in capped._pools


def test_reset_uses_the_seed_init_state_and_settles():
    b = _brancher()
    s0, s2 = b.snapshot(100, []), b.snapshot(102, [])  # task 0, init states 1 and 2
    assert s0.task == "put object 0 in the basket" and str(s0.obs["task"]) == s0.task
    assert not np.array_equal(s0.state, s2.state)
    env = b._envs_for([100])[0]
    assert env.env._env.env.timestep == 10  # lerobot's settle steps
    assert isinstance(s0.extra["libero"].sim_state, np.ndarray)


def test_replay_restore_and_branches_are_exact():
    b = _brancher()
    rng = np.random.default_rng(0)
    prefix = np.c_[rng.uniform(-1, 1, (12, 6)), np.ones(12)]
    snap = b.snapshot(101, prefix)
    # the same state again from replay, checked against the recorded one
    b.snapshot(101, prefix, live_state=snap.state)
    with pytest.raises(AssertionError):
        b.snapshot(101, prefix, live_state=snap.state + 1e-3)
    acts = np.c_[rng.uniform(-1, 1, (8, 6)), -np.ones(8)]
    a = b.rollout(snap, acts, branch_after=N_EXEC)
    # restore into another pooled env of the task gives the same branch
    envs = b._envs_for([101, 101])
    b._restore(envs[1], snap)
    other = [b._step(envs[1], x, render=True)[1] for x in acts]
    np.testing.assert_array_equal(a.dense, other)
    # a snapshot without the captured control state falls back to a checked replay
    bare = Snapshot(**{**snap.__dict__, "extra": {}})
    np.testing.assert_array_equal(b.rollout(bare, acts).frames, a.frames)
    # the branch snapshot continues exactly like the longer rollout
    tail = b.rollout(a.branch, acts[N_EXEC:])
    np.testing.assert_array_equal(tail.dense, a.dense[N_EXEC:])


def test_bad_chunks_for_delta_actions():
    default = np.array([[0.2, -0.4, 0.1, 0.0, 0.3, -0.1, 1.0]] * 3)
    bad = _brancher().bad_chunks(default, {})
    np.testing.assert_array_equal(bad["hold"][:, :6], 0.0)
    np.testing.assert_array_equal(bad["hold"][:, 6], 1.0)
    np.testing.assert_allclose(bad["reverse"][:, :6], -default[:, :6])
    np.testing.assert_array_equal(bad["reverse"][:, 6], 1.0)


def test_vla_adapter_seeding_rows_and_batch():
    pol = _policy()
    obs = libero_obs(StubLeRobotLiberoEnv(0)._format_raw_obs(_Scene()._get_observations()), "t")
    batched = {k: np.stack([v, v, v]) for k, v in obs.items()}
    pol.reset(3, seed=5)
    pol.observe(batched)
    a = pol.sample_chunks(2, rows=[0, 2])
    assert a.shape == (2, 2, CHUNK, 7) and pol.policy.resets == 1
    assert not np.allclose(a[0, 0], a[0, 1])  # samples differ by their noise
    pol.reset(3, seed=5)
    pol.observe(batched)
    np.testing.assert_array_equal(pol.sample_chunks(2, rows=[0, 2]), a)  # own generator: reproducible
    batch = pol.policy.calls[-1]
    assert batch["observation.images.image"].dtype == torch.float32
    assert float(batch["observation.images.image"].max()) <= 1.0 and batch["task"] == ["t"] * 4
    with pytest.raises(ValueError, match="n_action_steps"):
        _policy(action_dim=7).__class__(_StubVLA(), None, None, "cpu", n_action_steps=CHUNK + 1)


def test_dreamer_video_features(monkeypatch):
    monkeypatch.setattr(predictor_module, "VJEPA2Encoder", _StubVideoEncoder)
    torch.manual_seed(0)
    model = randomize(Predictor(tiny_config(use_video_conditioning=True, video_channels=16)))
    model.eval().requires_grad_(False)
    d = Dreamer(model, GlobalLatentReward(_MeanCalibrated(), model), denoise_steps=2, autocast_dtype=None)
    assert d.uses_video
    hist_img = torch.rand(1, 5, 224, 224, 3) * 2 - 1
    hist = model.encode_history(hist_img)
    knots = torch.zeros(2, 5, 2)
    state = torch.zeros(1, 2)
    noise = d.sample_noise()
    with pytest.raises(NotImplementedError, match="video_features"):
        d.dream(hist, knots, state, noise)
    feats = d.set_video_history(hist_img)
    out = d.dream(hist, knots, state, noise)
    ref = model.dream(hist.expand(2, -1, -1, -1), actions=knots, state=state.expand(2, -1), denoise_steps=2,
                      noise=noise.expand(2, -1, -1, -1), video_features=feats)
    torch.testing.assert_close(out, ref)
    # without video conditioning the call is a no-op
    plain = Dreamer(randomize(Predictor(tiny_config())), GlobalLatentReward(_MeanCalibrated(), model),
                    denoise_steps=2, autocast_dtype=None)
    assert not plain.uses_video and plain.set_video_history(hist_img) is None


# ---------------------------------------------------------------- harness table


class _MeanCalibrated:
    def calibrated(self, latents):
        return latents.float().mean(dim=(-1, -2))


def _predictor(video: bool, monkeypatch):
    kw = {"max_action_dim": 8, "max_state_dim": 8, "history_offsets": [-12, -9, -6, -3, 0],
          "future_offsets": [3, 6, 9, 12, 15], "action_offsets": [0, 3, 6, 9, 12]}
    if video:
        monkeypatch.setattr(predictor_module, "VJEPA2Encoder", _StubVideoEncoder)
        kw.update(use_video_conditioning=True, video_channels=16)
    torch.manual_seed(0)
    model = randomize(Predictor(tiny_config(**kw)))
    model.eval().requires_grad_(False)
    model.checkpoint_info = {"state_dict_sha256": "d" * 64, "weights": "ema", "path": "wm.pt", "step": 3}
    return model


def _world_model(predictor):
    act = NormStat(mean=np.zeros(7), std=np.full(7, 0.5), min=-np.ones(7), max=np.ones(7))
    st = NormStat(mean=np.zeros(8), std=np.ones(8), min=np.full(8, -3.0), max=np.full(8, 3.0))
    mapper = ActionSpaceMapper(act, st, torch.device("cpu"))
    layout = layout_from_config(predictor.config, 1, N_EXEC, policy_horizon=CHUNK)
    return WorldModel(predictor, mapper, layout, denoise_steps=2, autocast_dtype=None)


@pytest.mark.parametrize("video", [False, True])
def test_libero_harness_table_reads_into_the_value_head(tmp_path, monkeypatch, video):
    predictor = _predictor(video, monkeypatch)
    wm = _world_model(predictor)
    assert wm.uses_video == video
    cfg = HarnessConfig(env="libero", seed_base=100, num_episodes=6, num_anchors=6, n_policy=2, n_perturb=2,
                        continuations=2, noise_draws=2, max_steps=40, sweep_extra=2, episode_batch=3,
                        continuation_batch=8, denoise_steps=2, env_low=-1.0, env_high=1.0,
                        max_delta_model=0.06)
    brancher, policy = _brancher(task_ids=(0, 1, 2), max_pooled_envs=12), _policy()
    prov = {"git": {}, "checkpoint": predictor.checkpoint_info}
    out = generate(cfg, brancher, policy, wm, tmp_path / "ds", provenance=prov,
                   fingerprint_extra={"policy_id": "stub/pi05", "libero": brancher.describe()},
                   meta_extra={"libero": {"suite": "libero_stub", "task_ids": [0, 1, 2]}}, log=lambda m: None)

    meta = json.loads((out / "meta.json").read_text())
    assert meta["config"]["env"] == "libero" and meta["env"]["episodes"]["task_ids"] == [0, 1, 2]
    assert meta["libero"]["suite"] == "libero_stub"
    assert json.loads((out / "provenance.json").read_text())["checkpoint"] == predictor.checkpoint_info
    rows = load_rows(out)
    assert set(rows["task"]) <= {f"put object {k} in the basket" for k in range(3)}
    # each anchor: the core candidates in order, with LIBERO's hold / reverse
    for _aid, g in rows.groupby("anchor_id"):
        g = g.sort_values("candidate_id")
        core = g[g["source"].isin(CORE_SOURCES)]["source"].tolist()
        assert core == ["policy_default"] + ["policy"] * 2 + ["perturb"] * 2 + ["hold", "reverse"]
        assert all(len(c) == CHUNK and len(c[0]) == 7 for c in g["chunk"])
        z = np.load(out / g["latent_file"].iloc[0])
        n = len(g)
        assert z["real_frames"].shape == (n, 5, IMG, IMG, 3)
        assert z["dream_latents"].shape[:3] == (n, 2, 5) and z["agent_pos"].shape == (8,)
        # the default chunk replays the baseline episode
        ep = np.load(out / "episodes" / f"ep_{g['seed'].iloc[0]}.npz")
        t = int(g["t"].iloc[0])
        if t + N_EXEC <= len(ep["dense"]):
            assert g["G_short"].iloc[0] == pytest.approx(ep["dense"][t + N_EXEC - 1])
    # splits are per seed and within each task
    assert (rows.groupby("seed")["split"].nunique() == 1).all()
    assert (rows.groupby("seed")["task"].nunique() == 1).all()

    # the value-head trainer reads the table as written (libero_head.yaml: frame_indices auto)
    table = str(out / "candidates.parquet")
    df = load_tables([table])
    assert df["task"].notna().all() and df["task"].str.startswith("put object").all()
    assert table_split(df) is not None
    splits = split_from_labels(table_split(df))
    assert set(df.iloc[splits["train"]]["split"]) == {"train"}
    r = df.iloc[0]
    assert load_latent(r.current_latent).shape == load_latent(r.real_latents).shape[1:]
    assert load_latent(r.dream_latents).shape[:2] == (2, 5)
    assert resolve_frame_indices("auto", [table]) == list(wm.reward_frame_indices)
    from omegaconf import OmegaConf

    wcfg = OmegaConf.create({"world_model": {"checkpoint": None, "provenance_json": None, "use_ema": None,
                                             "allow_unverified": False}})
    fp, _ = _resolve_world_model(wcfg, [table])
    assert fp["state_dict_sha256"] == "d" * 64

    # evaluate from the cache, and the gradient gate through the simulator
    reward = GlobalLatentReward(_MeanCalibrated(), predictor)
    rep = evaluate(out, reward, "global_latent", wm, split="all", n_boot=20, n_subsets=2, sweep_ns=(2,),
                   brancher=brancher, policy=policy, gradient_refine=True, K=2, probes=2, log=lambda m: None)
    assert rep["n_anchors"] == 6 and "T1_real" in rep and "T2_dream_mean" in rep
    assert rep["T3_gradient"]["n_anchors"] == 6
    assert "skipped" in rep["T4_probes"]  # no hand-placed probe states on LIBERO


def test_fingerprint_ignores_new_fields_at_defaults():
    from scripts.refinement import KnotLayout

    class _WM:
        layout = KnotLayout(1, [0, 3], [3, 6], 8)
        history_offsets = [-3, 0]
        reward_frame_indices = [1]
        denoise_steps = 5
        autocast_dtype = None
        predictor = None

    fp = generation_fingerprint(HarnessConfig(), _WM(), True)
    assert "env" not in fp["config"] and "max_delta_model" not in fp["config"]
    fp = generation_fingerprint(HarnessConfig(env="libero", max_delta_model=0.06), _WM(), True)
    assert fp["config"]["env"] == "libero" and fp["config"]["max_delta_model"] == 0.06


# ---------------------------------------------------------------- closed loop


@pytest.mark.parametrize("video", [False, True])
def test_libero_closed_loop_conditions(monkeypatch, video):
    """null_refine reproduces baseline exactly; every other condition runs, with
    the instruction in the reward context and video features when needed."""
    from types import SimpleNamespace

    from scripts.libero_closed_loop import LoopParts, run_episode
    from scripts.refinement import FrameBuffer, RefineConfig

    predictor = _predictor(video, monkeypatch)
    wm = _world_model(predictor)
    seen_tasks = []

    class _Reward(GlobalLatentReward):
        def score(self, dream_latents, ctx, dream_frames=None):
            seen_tasks.append(ctx.task)
            return super().score(dream_latents, ctx, dream_frames)

    def parts():
        br = _brancher(task_ids=(0, 1), max_pooled_envs=20)
        dreamer = Dreamer(predictor, _Reward(_MeanCalibrated(), predictor), denoise_steps=2,
                          autocast_dtype=None, reward_frame_indices=wm.reward_frame_indices)
        fb = FrameBuffer(wm.history_offsets, torch.device("cpu"), encoder=predictor.encode_history)
        cfg = RefineConfig(theta=10.0, trigger="absolute", max_delta=0.06, env_low=-1.0, env_high=1.0,
                           K=2, accept_noise_draws=2, accept_se_mult=0.0, n_candidates=3)
        return LoopParts(br, _policy(), _policy(), dreamer, wm.mapper, wm.layout, fb, cfg)

    def run(cond, seed=100):
        args = SimpleNamespace(condition=cond, cooldown_chunks=1)
        return run_episode(parts(), seed, args, max_steps=24)

    base = run("baseline")
    assert base["chunk_stats"] == [] and base["task_id"] == 0 and base["init_state_id"] == 1
    null = run("null_refine")
    assert null["n_triggered"] > 0 and null["n_accepted"] == 0
    assert null["coverages"] == base["coverages"] and null["n_steps"] == base["n_steps"]
    assert null["final_state_sha256"] == base["final_state_sha256"]
    assert run("refine")["final_state_sha256"] != base["final_state_sha256"]  # accepted refinements act
    assert set(seen_tasks) == {"put object 0 in the basket"}
    for cond in ("refine", "best_of_n", "random_perturb", "resample", "policy_best_of_n", "oracle_best_of_n"):
        rec = run(cond, seed=101)
        assert rec["task_id"] == 1 and rec["n_triggered"] > 0, cond
        assert all(cs["condition"] == cond for cs in rec["chunk_stats"])
    oracle = run("oracle_best_of_n", seed=101)
    assert all("oracle_coverage" in (cs.get("realized") or {}) for cs in oracle["chunk_stats"])


def test_libero_head_config_trains_on_harness_output(tmp_path, monkeypatch):
    """configs/reward/libero_head.yaml, unchanged but for size, trains on the
    LIBERO harness directory (task-ID text input: no text-encoder download)."""
    from hydra import compose, initialize_config_dir

    from reward.train_value_head import train
    from reward.value_head import ValueHeadReward

    predictor = _predictor(False, monkeypatch)
    wm = _world_model(predictor)
    cfg = HarnessConfig(env="libero", seed_base=100, num_episodes=6, num_anchors=6, n_policy=2, n_perturb=2,
                        continuations=1, noise_draws=2, max_steps=32, sweep_extra=0, episode_batch=6,
                        denoise_steps=2, env_low=-1.0, env_high=1.0, max_delta_model=0.06)
    prov = {"git": {}, "checkpoint": predictor.checkpoint_info}
    out = generate(cfg, _brancher(task_ids=(0, 1, 2), max_pooled_envs=12), _policy(), wm, tmp_path / "ds",
                   provenance=prov, log=lambda m: None)
    from pathlib import Path

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent.parent / "configs" / "reward"),
                               version_base=None):
        hcfg = compose(config_name="libero_head", overrides=[
            f"data.tables=[{out / 'candidates.parquet'}]", f"output_dir={tmp_path / 'head'}",
            "text.kind=task_id", "model.d_model=16", "model.n_layers=1", "model.n_heads=2", "model.token_patch=1",
            "ensemble.size=2", "optim.epochs=1", "device=cpu"])
    assert hcfg.data.frame_indices == "auto" and hcfg.data.value_target == "G_out"
    res = train(hcfg)
    head = ValueHeadReward.load(res["checkpoint"], predictor=predictor, device="cpu")
    assert head.frame_indices == list(wm.reward_frame_indices)
    # the task-conditioned head through every gate that dreams, the gradient gate included
    rep = evaluate(out, head, "value_head", wm, split="all", n_boot=20, n_subsets=2, sweep_ns=(2,),
                   brancher=_brancher(task_ids=(0, 1, 2)), policy=_policy(), gradient_refine=True, K=2,
                   log=lambda m: None)
    assert rep["T3_gradient"]["n_anchors"] == 6 and "T2_dream_mean" in rep


def test_world_model_norm_stats_check():
    from envs.libero_harness import check_world_model_norm_stats

    good = {"action": {"min": [-1.0] * 7, "max": [1.0] * 7}, "state": {"min": [0.0] * 8, "max": [1.0] * 8}}
    check_world_model_norm_stats(good)
    with pytest.raises(ValueError, match="no action/state normalization"):
        check_world_model_norm_stats({"action": None, "state": None})
    with pytest.raises(ValueError, match="9-D state"):
        check_world_model_norm_stats({**good, "state": {"min": [0.0] * 9, "max": [1.0] * 9}})
