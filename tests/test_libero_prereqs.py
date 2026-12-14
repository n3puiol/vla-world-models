"""LIBERO prerequisites: video-conditioned dream(), LiberoBrancher, init-state cycling.

CPU only, no downloads. The V-JEPA encoder is replaced by a stub that returns
features of the right shape; the brancher logic runs on a stub simulator with
the same hidden control state as robosuite. Tests against real robosuite or
LIBERO are skipped unless those packages (and LIBERO's config) are installed.
"""

import copy
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import models.predictor as predictor_module
from envs.libero_branching import LiberoBrancher, unwrap_libero_control_env
from models.predictor import Predictor
from tests.conftest import randomize, tiny_config

REPO = Path(__file__).resolve().parent.parent
VIDEO_CHANNELS = 16
VIDEO_GRID = 4  # N_vid = 16 tokens per frame


def _load_init_states():
    spec = importlib.util.spec_from_file_location(
        "libero_init_states", REPO / "data" / "libero" / "vla" / "init_states.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


init_states = _load_init_states()


# ---------------------------------------------------------------------------
# 1. dream() on video-conditioned checkpoints
# ---------------------------------------------------------------------------


class _StubVideoEncoder(nn.Module):
    """Stands in for VJEPA2Encoder: [B, T, H, W, C] -> [B, T, N, C_vid].

    Deterministic in its input (pooled pixels through a fixed random
    projection), so predict_future and encode_video_history agree.
    """

    def __init__(self, config):
        super().__init__()
        g = torch.Generator().manual_seed(123)
        self.register_buffer("proj", torch.randn(3, config.video_channels, generator=g))

    def forward(self, x):
        b, t, h, w, c = x.shape
        pooled = F.adaptive_avg_pool2d(x.reshape(b * t, h, w, c).permute(0, 3, 1, 2), VIDEO_GRID)
        tokens = pooled.flatten(2).transpose(1, 2)  # [B*T, N, 3]
        return torch.tanh(tokens @ self.proj).reshape(b, t, VIDEO_GRID * VIDEO_GRID, -1)


@pytest.fixture
def video_predictor(monkeypatch):
    monkeypatch.setattr(predictor_module, "VJEPA2Encoder", _StubVideoEncoder)
    torch.manual_seed(0)
    model = randomize(
        Predictor(tiny_config(use_video_conditioning=True, video_channels=VIDEO_CHANNELS))
    )
    model.eval()
    model.requires_grad_(False)
    return model


def _inputs(b=1, h=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(b, h, 224, 224, 3, generator=g) * 2 - 1
    actions = torch.rand(b, h, 2, generator=g) * 2 - 1
    state = torch.rand(b, 2, generator=g) * 2 - 1
    return images, actions, state


def test_encode_video_history_shape(video_predictor):
    images, _, _ = _inputs()
    feats = video_predictor.encode_video_history(images)
    assert feats.shape == (1, 5, VIDEO_GRID * VIDEO_GRID, VIDEO_CHANNELS)
    assert not feats.requires_grad


def test_dream_video_matches_predict_future(video_predictor):
    images, actions, state = _inputs()
    am = torch.ones_like(actions, dtype=torch.bool)
    sm = torch.ones_like(state, dtype=torch.bool)
    steps = 4  # Euler branch of predict_future
    torch.manual_seed(1)
    ref = video_predictor.predict_future({"image": images}, actions=actions, state=state,
                                         action_mask=am, state_mask=sm, denoise_steps=steps)
    torch.manual_seed(1)
    noise = torch.randn_like(ref)
    latents = video_predictor.encode_history(images)
    feats = video_predictor.encode_video_history(images)
    with torch.no_grad():
        out = video_predictor.dream(latents, actions=actions, state=state, action_mask=am,
                                    state_mask=sm, denoise_steps=steps, noise=noise,
                                    video_features=feats)
        no_video = video_predictor.dream(latents, actions=actions, state=state, action_mask=am,
                                         state_mask=sm, denoise_steps=steps, noise=noise,
                                         video_features=torch.zeros_like(feats))
    assert torch.allclose(ref, out, atol=1e-5)
    # the features are actually used
    assert (no_video - out).abs().max().item() > 1e-4


def test_dream_video_expands_across_candidates(video_predictor):
    images, _, state = _inputs()
    b = 3
    g = torch.Generator().manual_seed(5)
    actions = torch.rand(b, 5, 2, generator=g) * 2 - 1
    latents = video_predictor.encode_history(images).expand(b, -1, -1, -1)
    feats = video_predictor.encode_video_history(images)
    noise = torch.randn(1, 5, latents.shape[2], latents.shape[3], generator=g).expand(b, -1, -1, -1)
    with torch.no_grad():
        shared = video_predictor.dream(latents, actions=actions, state=state.expand(b, -1),
                                       denoise_steps=2, noise=noise, video_features=feats)
        explicit = video_predictor.dream(latents, actions=actions, state=state.expand(b, -1),
                                         denoise_steps=2, noise=noise,
                                         video_features=feats.repeat(b, 1, 1, 1))
        single = video_predictor.dream(latents[1:2], actions=actions[1:2], state=state,
                                       denoise_steps=2, noise=noise[1:2], video_features=feats)
    assert shared.shape[0] == b
    assert torch.allclose(shared, explicit, atol=1e-6)
    assert torch.allclose(shared[1:2], single, atol=1e-5)
    with pytest.raises(ValueError, match="does not match"):
        video_predictor.dream(latents, actions=actions, state=state.expand(b, -1), denoise_steps=2,
                              noise=noise, video_features=feats.repeat(2, 1, 1, 1))


@pytest.mark.parametrize("ckpt", [False, True])
def test_dream_video_gradients_flow_to_actions(video_predictor, ckpt):
    images, actions, state = _inputs()
    latents = video_predictor.encode_history(images)
    feats = video_predictor.encode_video_history(images)
    noise = torch.randn(1, 5, latents.shape[2], latents.shape[3])
    actions = actions.clone().requires_grad_(True)
    with torch.enable_grad():
        out = video_predictor.dream(latents, actions=actions, state=state, denoise_steps=2,
                                    noise=noise, video_features=feats, use_grad_checkpointing=ckpt)
        out.mean().backward()
    assert actions.grad is not None
    assert torch.isfinite(actions.grad).all()
    assert actions.grad.abs().max().item() > 0
    assert not video_predictor._diffusion_transformer.training  # mode restored


def test_dream_video_errors(video_predictor, tiny_predictor):
    images, actions, state = _inputs()
    latents = video_predictor.encode_history(images)
    with pytest.raises(NotImplementedError, match="video_features"):
        video_predictor.dream(latents, actions=actions, state=state, denoise_steps=2)
    vae_latents = tiny_predictor.encode_history(images)
    with pytest.raises(ValueError, match="use_video_conditioning=False"):
        tiny_predictor.dream(vae_latents, actions=actions, state=state, denoise_steps=2,
                             video_features=torch.zeros(1, 5, 16, VIDEO_CHANNELS))
    with pytest.raises(ValueError, match="video-conditioned"):
        tiny_predictor.encode_video_history(images)


# ---------------------------------------------------------------------------
# 2. LiberoBrancher on a stub simulator
# ---------------------------------------------------------------------------


class _State:
    def __init__(self, time, qpos, qvel):
        self.time, self.qpos, self.qvel = time, qpos, qvel

    def flatten(self):
        return np.concatenate([[self.time], self.qpos, self.qvel])


class _Data:
    def __init__(self, n):
        self.time = 0.0
        self.qpos = np.zeros(n)
        self.qvel = np.zeros(n)
        self.qacc_warmstart = np.zeros(n)
        self.ctrl = np.zeros(n)


class _Sim:
    """MuJoCo-like: flattened state is [time, qpos, qvel]; forward() rewrites
    the warm start, as mj_forward does."""

    def __init__(self, n=3, restore_noise=0.0):
        self.data = _Data(n)
        self.n = n
        self.restore_noise = restore_noise

    def get_state(self):
        d = self.data
        return _State(d.time, d.qpos.copy(), d.qvel.copy())

    def set_state_from_flattened(self, flat):
        d, n = self.data, self.n
        d.time = float(flat[0])
        d.qpos[:] = flat[1:1 + n] + self.restore_noise
        d.qvel[:] = flat[1 + n:1 + 2 * n]

    def forward(self):
        self.data.qacc_warmstart[:] = 0.7 * self.data.qvel


class _Controller:
    def __init__(self, sim):
        self.sim = sim
        self.goal_pos = np.zeros(3)
        self.goal_ori = np.zeros(3)
        self.use_delta = True
        self.n_updates = 0

    def update(self, force=False):
        # robosuite 1.4 Controller.update(force=True) calls sim.forward(),
        # which rewrites the warm start
        self.n_updates += 1
        if force:
            self.sim.forward()


class _Gripper:
    def __init__(self):
        self.current_action = np.zeros(2)


class _Robot:
    def __init__(self, sim):
        self.controller = _Controller(sim)
        self.gripper = _Gripper()


class _RobosuiteLike:
    """Dynamics that depend on the hidden control state, like robosuite's:
    goal_ori is only updated by a non-zero rotation delta, and the gripper
    integrates sign(action)."""

    def __init__(self, restore_noise=0.0, horizon=1000):
        self.horizon = horizon
        self.sim = _Sim(restore_noise=restore_noise)
        self.robots = [_Robot(self.sim)]
        self.timestep = 0
        self.cur_time = 0.0
        self.done = False
        self.parsed_problem = {"goal_state": [("above", "x0"), ("above", "x1")]}
        self.n_post_process = 0

    def _eval_predicate(self, state):
        return bool(self.sim.data.qpos[int(state[1][1])] > 1.0)

    def _check_success(self):
        return all(self._eval_predicate(s) for s in self.parsed_problem["goal_state"])

    def _post_process(self):
        self.n_post_process += 1

    def _update_observables(self, force=False):
        pass

    def _get_observations(self):
        q = self.sim.data.qpos.copy()
        return {"agentview_image": np.full((4, 4, 3), q[0]), "robot0_eef_pos": q}

    def step(self, action):
        if self.done:
            raise ValueError("executing action in terminated episode")
        a = np.asarray(action, dtype=float)
        d, robot = self.sim.data, self.robots[0]
        self.timestep += 1
        self.sim.forward()
        if np.any(a[3:6] != 0):
            robot.controller.goal_ori = robot.controller.goal_ori + a[3:6]
        robot.controller.goal_pos = d.qpos + 0.1 * a[:3]
        g = robot.gripper
        g.current_action = np.clip(g.current_action + np.array([-1.0, 1.0]) * 0.2 * np.sign(a[6]), -1, 1)
        acc = (robot.controller.goal_pos - d.qpos) + 0.05 * robot.controller.goal_ori \
            + 0.03 * g.current_action[1] + 0.01 * d.qacc_warmstart
        d.qvel[:] = 0.9 * d.qvel + acc
        d.qpos[:] = d.qpos + 0.5 * d.qvel
        d.time += 0.05
        d.qacc_warmstart[:] = acc
        self.cur_time += 0.05
        self.done = self.timestep >= self.horizon
        # LIBERO returns success as `done`, not the horizon flag
        return self._get_observations(), 0.0, self._check_success(), {}


class _ControlEnvLike:
    def __init__(self, restore_noise=0.0, horizon=1000):
        self.env = _RobosuiteLike(restore_noise, horizon)

    def step(self, action):
        return self.env.step(action)

    def check_success(self):
        return self.env._check_success()


def _actions(rng, k, zero_rot=True):
    a = rng.uniform(-1, 1, (k, 7))
    if zero_rot:
        a[:, 3:6] = 0.0
    a[: k // 2, 6], a[k // 2:, 6] = 1.0, -1.0
    return a


def _warm_up(env, rng, n=10):
    for _ in range(n):
        env.step(rng.uniform(-1, 1, 7))


def test_brancher_rollout_matches_original_continuation():
    env = _ControlEnvLike()
    br = LiberoBrancher(env)
    rng = np.random.default_rng(0)
    _warm_up(env, rng)
    snap = br.snapshot(t=10)
    actions = _actions(rng, 8)
    ref = []
    for a in actions:
        env.step(a)
        ref.append(br.sim_state())
    _warm_up(env, rng, 15)  # move the hidden state away

    res = br.rollout(snap, actions)
    assert np.array_equal(res.final_snapshot.sim_state, ref[-1])
    assert res.n_steps == 8 and len(res.frames) == 8
    assert res.final_snapshot.meta == {"t": 10}
    assert env.env.timestep == snap.counters["timestep"] + 8

    # A restore of the flattened sim state alone (LIBERO's set_init_state) diverges
    _warm_up(env, rng, 15)
    env.env.sim.set_state_from_flattened(snap.sim_state)
    env.env.sim.forward()
    naive = None
    for a in actions:
        env.step(a)
        naive = br.sim_state()
    assert np.abs(naive - ref[-1]).max() > 1e-3


def test_brancher_restore_is_exact_and_independent():
    env = _ControlEnvLike()
    br = LiberoBrancher(env)
    rng = np.random.default_rng(1)
    _warm_up(env, rng)
    snap = br.snapshot()
    saved = copy.deepcopy(snap)
    br.rollout(snap, _actions(rng, 5, zero_rot=False))
    # rolling out does not mutate the snapshot
    assert np.array_equal(snap.sim_state, saved.sim_state)
    assert np.array_equal(snap.controllers[0]["goal_ori"], saved.controllers[0]["goal_ori"])
    obs = br.restore(snap)
    assert np.array_equal(br.sim_state(), snap.sim_state)
    assert np.array_equal(env.env.sim.data.qacc_warmstart, snap.qacc_warmstart)  # survives forward()
    assert np.array_equal(env.env.robots[0].gripper.current_action, snap.grippers[0][0])
    assert env.env.timestep == snap.counters["timestep"]
    assert env.env.robots[0].controller.n_updates > 0
    assert env.env.n_post_process > 0
    assert np.array_equal(obs["robot0_eef_pos"], snap.sim_state[1:4])
    br.assert_deterministic(snap, _actions(rng, 6))


class _PushPolicy:
    """Pushes x0 up first, then x1; returns 3-step chunks."""

    def __init__(self, sign=1.0):
        self.sign = sign
        self.resets = 0
        self.calls = 0

    def reset(self):
        self.resets += 1

    def __call__(self, qpos):
        self.calls += 1
        a = np.zeros((3, 7))
        a[:, 0 if qpos[0] <= 1.2 else 1] = self.sign
        return a


def _reach_success(env, br):
    pol = _PushPolicy()
    snap0 = br.snapshot()
    res = br.continue_with_policy(snap0, pol, max_steps=200)
    assert res.success
    br.restore(res.final_snapshot)
    return res.final_snapshot


def test_snapshot_that_is_already_a_success():
    env = _ControlEnvLike()
    br = LiberoBrancher(env, obs_fn=lambda obs: obs["robot0_eef_pos"])
    won = _reach_success(env, br)

    pol = _PushPolicy()
    res = br.continue_with_policy(won, pol, max_steps=50)
    assert res.success and res.steps_to_success == 0 and res.n_steps == 0
    assert pol.calls == 0 and pol.resets == 1
    assert res.predicate_fraction == 1.0
    assert np.array_equal(res.final_snapshot.sim_state, won.sim_state)

    stopped = br.rollout(won, np.zeros((4, 7)), stop_on_success=True)
    assert stopped.n_steps == 0 and stopped.steps_to_success == 0

    # actions that undo the goal still count the success at step 0
    undo = np.zeros((40, 7))
    undo[:, :2] = -1.0
    res = br.rollout(won, undo)
    assert res.n_steps == 40 and res.success and res.steps_to_success == 0
    assert res.predicate_fraction == 0.0 and not env.check_success()


def test_branch_stops_at_the_simulator_horizon():
    env = _ControlEnvLike(horizon=12)
    br = LiberoBrancher(env, obs_fn=lambda obs: obs["robot0_eef_pos"])
    rng = np.random.default_rng(3)
    _warm_up(env, rng, 11)
    snap = br.snapshot()  # one step before the horizon
    assert not snap.counters["done"]

    res = br.rollout(snap, _actions(rng, 4))
    assert res.n_steps == 1 and res.horizon_reached
    assert res.final_snapshot.counters["done"]

    pol = _PushPolicy()
    res = br.continue_with_policy(snap, pol, max_steps=10)
    assert res.n_steps == 1 and res.horizon_reached and pol.calls == 1

    # restoring an already-terminated snapshot executes nothing
    ended = res.final_snapshot
    res = br.rollout(ended, _actions(rng, 3))
    assert res.n_steps == 0 and res.horizon_reached
    pol = _PushPolicy()
    res = br.continue_with_policy(ended, pol, max_steps=10)
    assert res.n_steps == 0 and pol.calls == 0
    assert not br.rollout(snap, np.zeros((0, 7))).horizon_reached


def test_assert_deterministic_detects_inexact_restore():
    env = _ControlEnvLike(restore_noise=1e-6)
    br = LiberoBrancher(env)
    _warm_up(env, np.random.default_rng(2))
    snap = br.snapshot()
    with pytest.raises(AssertionError, match="restore is not exact"):
        br.assert_deterministic(snap)
    br.assert_deterministic(snap, atol=1e-5)


def test_predicate_fraction_success_and_policy_continuation():
    env = _ControlEnvLike()
    br = LiberoBrancher(env, obs_fn=lambda obs: obs["robot0_eef_pos"])
    snap = br.snapshot()
    assert br.predicate_fraction() == 0.0

    class Policy:
        """Pushes x0 up first, then x1; returns 3-step chunks."""

        def __init__(self):
            self.resets = 0
            self.calls = 0

        def reset(self):
            self.resets += 1

        def __call__(self, qpos):
            self.calls += 1
            a = np.zeros((3, 7))
            a[:, 0 if qpos[0] <= 1.2 else 1] = 1.0
            return a

    pol = Policy()
    res = br.continue_with_policy(snap, pol, max_steps=200)
    assert pol.resets == 1
    assert res.success and res.steps_to_success == res.n_steps < 200
    assert res.predicate_fraction == 1.0
    assert 0.5 in res.predicate_fractions  # one of two predicates before both
    assert res.frames == []

    pol2 = Policy()
    capped = br.continue_with_policy(snap, pol2, max_steps=2, record_frames=True)
    assert capped.n_steps == 2 and not capped.success and len(capped.frames) == 2
    assert capped.steps_to_success is None

    # the same continuation from the same snapshot is reproducible
    again = br.continue_with_policy(snap, Policy(), max_steps=200)
    assert np.array_equal(again.final_snapshot.sim_state, res.final_snapshot.sim_state)


def test_rollout_rejects_bad_shapes_and_handles_no_goal():
    env = _ControlEnvLike()
    br = LiberoBrancher(env)
    snap = br.snapshot()
    with pytest.raises(ValueError, match="actions must be"):
        br.rollout(snap, np.zeros(7))
    env.env.parsed_problem = {}
    assert br.predicate_fraction() is None


def test_unwrap_lerobot_wrappers():
    control = _ControlEnvLike()

    class LerobotLiberoEnv:
        init_states = True

        def __init__(self):
            self._env = None

        def _ensure_env(self):
            self._env = control

        def _format_raw_obs(self, raw):
            return {"wrapped": raw}

    class SyncVec:
        def __init__(self, env):
            self.envs = [env]

    class LocalVec:
        def __init__(self, env):
            self._envs, self._env = [], env

        def _build(self):
            self._envs.append(self._env)

    for wrap in (lambda e: e, SyncVec, LocalVec):
        env = wrap(LerobotLiberoEnv())
        assert unwrap_libero_control_env(env) is control
    br = LiberoBrancher.from_lerobot(SyncVec(LerobotLiberoEnv()))
    assert br.env is control
    assert "wrapped" in br.obs_fn({})
    with pytest.raises(TypeError):
        unwrap_libero_control_env(object())


# ---------------------------------------------------------------------------
# 3. Init-state cycling (lerobot 0.4.3 and 0.7.1 semantics)
# ---------------------------------------------------------------------------


class _LiberoEnv043:
    """lerobot 0.4.3: _init_state_id = episode_index, never advanced."""

    def __init__(self, episode_index=0, n=50):
        self._init_states = list(range(100, 100 + n))
        self.episode_index = episode_index
        self._init_state_id = episode_index
        self.used = []

    def reset(self, seed=None):
        self.used.append(self._init_states[self._init_state_id] - 100)


class _LiberoEnv071:
    """lerobot 0.7.1: init_state_id advances by n_envs after each reset."""

    def __init__(self, episode_index=0, n_envs=1, n=50):
        self._init_states = list(range(100, 100 + n))
        self.episode_index = episode_index
        self._reset_stride = n_envs
        self.init_state_id = episode_index
        self.used = []

    def reset(self, seed=None):
        self.used.append(self._init_states[self.init_state_id % len(self._init_states)] - 100)
        self.init_state_id += self._reset_stride


class _SyncVec:
    def __init__(self, env):
        self.envs = [env]


class _LocalVec:
    def __init__(self, env):
        self._envs, self._pending = [], env

    def _build(self):
        self._envs.append(self._pending)


@pytest.mark.parametrize("env_cls,vec_cls", [(_LiberoEnv043, _SyncVec), (_LiberoEnv071, _LocalVec)])
def test_rebuilt_n_envs_1_env_always_uses_state_0_and_fix_cycles(env_cls, vec_cls):
    n_states = 7
    # Before the fix: a fresh n_envs=1 env per episode (as the dataset script does)
    before = []
    for _ in range(10):
        env = env_cls(n=n_states)
        env.reset()
        before += env.used
    assert before == [0] * 10

    # After the fix: set the id from the task's episode counter before the reset
    after = []
    for task_episode in range(10):
        env = env_cls(n=n_states)
        vec = vec_cls(env)
        n = init_states.set_vec_env_init_state(
            vec, init_states.init_state_for_episode(task_episode, n_states)
        )
        assert n == n_states
        env.reset()
        after += env.used
    assert after == [k % n_states for k in range(10)]


def test_persistent_env_semantics_differ_between_versions():
    old, new = _LiberoEnv043(), _LiberoEnv071()
    for _ in range(3):
        old.reset()
        new.reset()
    assert old.used == [0, 0, 0]  # 0.4.3 never advances
    assert new.used == [0, 1, 2]  # 0.7.1 advances by n_envs


def test_init_state_helpers_validate():
    env = _LiberoEnv043(n=5)
    with pytest.raises(ValueError, match="out of range"):
        init_states.set_init_state_id(env, 5)
    with pytest.raises(ValueError):
        init_states.init_state_for_episode(3, 0)
    with pytest.raises(TypeError):
        init_states.inner_libero_envs(object())
    two = _SyncVec(env)
    two.envs.append(_LiberoEnv043())
    with pytest.raises(ValueError, match="n_envs=1"):
        init_states.set_vec_env_init_state(two, 0)
    no_states = _LiberoEnv043()
    no_states._init_states = None
    with pytest.raises(ValueError, match="init_states=False"):
        init_states.n_init_states(no_states)


# ---------------------------------------------------------------------------
# 4. Real simulators (skipped unless installed)
# ---------------------------------------------------------------------------


class _RobosuiteControl:
    def __init__(self, env):
        self.env = env

    def step(self, action):
        return self.env.step(action)

    def check_success(self):
        return self.env._check_success()


def _branch_vs_original(control, br, rng, steps=12):
    snap = br.snapshot()
    actions = _actions(rng, steps)
    ref = []
    for a in actions:
        control.step(a)
        ref.append(br.sim_state())
    for _ in range(10):
        control.step(rng.uniform(-1, 1, 7))
    res = br.rollout(snap, actions)
    br.assert_deterministic(snap, actions)
    return np.abs(res.final_snapshot.sim_state - ref[-1]).max()


def test_real_robosuite_branch_is_exact():
    suite = pytest.importorskip("robosuite")
    try:
        from robosuite import load_controller_config

        env = suite.make(
            "Lift", robots="Panda",
            controller_configs=load_controller_config(default_controller="OSC_POSE"),
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
            horizon=1000, control_freq=20,
        )
    except Exception as e:  # e.g. a MuJoCo version robosuite 1.4 does not support
        pytest.skip(f"robosuite Lift env unavailable: {e}")
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.step(rng.uniform(-1, 1, 7))
    br = LiberoBrancher(_RobosuiteControl(env), frame_key="robot0_eef_pos")
    assert _branch_vs_original(br.env, br, rng) == 0.0


def _libero_configured() -> bool:
    cfg = Path(os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))) / "config.yaml"
    return cfg.exists()


@pytest.mark.skipif(not _libero_configured(), reason="LIBERO config.yaml not found")
def test_real_libero_branch_is_exact():
    pytest.importorskip("libero.libero")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = task_suite.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    import numpy.core.multiarray as multiarray

    safe = [(multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
            type(np.dtype("float64"))]
    with torch.serialization.safe_globals(safe):
        states = torch.load(path)
    env = ControlEnv(bddl_file_name=bddl, has_renderer=False, has_offscreen_renderer=False,
                     use_camera_obs=False)
    try:
        env.seed(0)
        env.reset()
        env.set_init_state(states[3])
        rng = np.random.default_rng(0)
        for _ in range(30):
            env.step(np.r_[rng.uniform(-0.5, 0.5, 6), rng.choice([-1.0, 1.0])])
        br = LiberoBrancher(env, frame_key="robot0_eef_pos")
        assert br.predicate_fraction() == 0.0
        assert _branch_vs_original(env, br, rng) == 0.0
    finally:
        env.close()
