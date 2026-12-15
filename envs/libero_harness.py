"""LIBERO in the branching harness and the LIBERO closed loop.

Pieces:

- LiberoEpisodes: maps an episode seed to (task id, init state id), so the
  harness's seed-based bookkeeping (anchors, splits, resume fingerprints)
  carries over from PushT unchanged.
- LiberoSimBrancher: envs.branching.SimBrancher on lerobot's own LIBERO env
  (`lerobot.sim.integrations.libero.LiberoEnv`), so resets (init state plus
  the 10 settle steps), image orientation and the 8-D state match what
  lerobot-eval feeds pi0.5. Branches restore the full control state with
  envs.libero_branching.LiberoBrancher instead of replaying the prefix.
- LerobotVLABatchPolicy: envs.branching.BatchPolicy over a lerobot chunking
  VLA (pi0.5), with seeded flow-matching noise per sample.

Observations are flat dicts of numpy arrays, as the harness expects:
    pixels     [H, W, 3] uint8  agentview, rotated 180 degrees (lerobot's
                                LIBERO convention); the world model's frames
    image2     [H, W, 3] uint8  wrist camera, same rotation
    agent_pos  [8] float32      eef position, eef axis-angle, gripper qpos
    task       str (0-d array)  the instruction
Nothing here imports LIBERO or lerobot at module load, so the logic is
testable with stub envs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from envs.branching import Obs, SimBrancher, Snapshot
from envs.libero_branching import LiberoBrancher, unwrap_libero_control_env

# lerobot.sim.integrations.libero.TASK_SUITE_MAX_STEPS (copied so this module
# imports without LIBERO)
SUITE_MAX_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
ACTION_DIM = 7
ACTION_LOW, ACTION_HIGH = -1.0, 1.0
GRIPPER_DIM = 6


STATE_DIM = 8


def check_world_model_norm_stats(norm_stats: dict | None, source: str = "the checkpoint") -> None:
    """A LIBERO world model must store its own action / state normalization
    (the closed loop would otherwise fall back to PushT's), for 7-D actions and
    the 8-D state this module feeds it (eef pos, eef axis-angle, gripper qpos)."""
    ns = norm_stats or {}
    if not (ns.get("action") and ns.get("state")):
        raise ValueError(f"{source} stores no action/state normalization; train the LIBERO world model "
                         "with the current scripts/train.py (configs/libero_v2.yaml)")
    dims = {k: len(np.asarray(ns[k]["min"]).reshape(-1)) for k in ("action", "state")}
    if dims != {"action": ACTION_DIM, "state": STATE_DIM}:
        raise ValueError(f"{source} normalizes {dims['action']}-D actions and a {dims['state']}-D state; "
                         f"the LIBERO harness feeds {ACTION_DIM}-D actions and lerobot's {STATE_DIM}-D state")


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> axis-angle, as lerobot's LIBERO integration (zeros near identity)."""
    quat = np.asarray(quat, dtype=np.float32)
    w = np.clip(quat[..., 3], -1, 1)
    den = np.sqrt(np.maximum(1 - w * w, 0))
    scale = np.divide(2 * np.arccos(w), den, out=np.zeros_like(den), where=den > 1e-10)
    return (quat[..., :3] * scale[..., None]).astype(np.float32)


def libero_obs(formatted: dict, task: str) -> Obs:
    """A lerobot LiberoEnv observation (`_format_raw_obs`) -> the harness's flat dict.

    Mirrors `lerobot.sim.integrations.libero.canonical_observation`: images
    rotated by 180 degrees, state = eef pos + eef axis-angle + gripper qpos.
    """
    pixels = formatted["pixels"]
    rs = formatted["robot_state"]
    out: Obs = {
        "pixels": np.ascontiguousarray(np.asarray(pixels["image"])[::-1, ::-1]),
        "agent_pos": np.concatenate([
            np.asarray(rs["eef"]["pos"], dtype=np.float32),
            quat_to_axisangle(rs["eef"]["quat"]),
            np.asarray(rs["gripper"]["qpos"], dtype=np.float32),
        ]).astype(np.float32),
        "task": np.asarray(task),
    }
    if "image2" in pixels:
        out["image2"] = np.ascontiguousarray(np.asarray(pixels["image2"])[::-1, ::-1])
    return out


@dataclasses.dataclass
class LiberoEpisodes:
    """Episode seed -> (task id, init state id).

    Episode i = seed - seed_base runs task task_ids[i % n_tasks] from init
    state (init_state_offset + i // n_tasks) % n_init_states. Consecutive
    seeds therefore cycle through the tasks, and each task walks through its
    init states from the offset on. Keep the offsets of the harness (training
    and gate data) and of the final closed-loop evaluation disjoint so the
    final scenes are never seen in training (see slurm/a100/README.md).
    """

    suite: str
    task_ids: list[int]
    seed_base: int
    init_state_offset: int = 0
    n_init_states: int = 50

    def index(self, seed: int) -> int:
        i = int(seed) - self.seed_base
        if i < 0:
            raise ValueError(f"seed {seed} is below seed_base {self.seed_base}")
        return i

    def task_id(self, seed: int) -> int:
        return int(self.task_ids[self.index(seed) % len(self.task_ids)])

    def init_state_id(self, seed: int) -> int:
        return (self.init_state_offset + self.index(seed) // len(self.task_ids)) % self.n_init_states

    def describe(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class _Slot:
    """One pooled env: the lerobot LiberoEnv, its brancher, its task."""

    env: Any
    brancher: LiberoBrancher
    task_id: int


class LiberoSimBrancher(SimBrancher):
    """SimBrancher over lerobot LiberoEnvs, one env pool per task.

    Args:
        episodes: the seed -> (task, init state) map.
        env_factory: task_id -> a lerobot LiberoEnv (obs_type
            "pixels_agent_pos", n_envs=1). Built lazily; the factory is
            called again for every extra env a batched continuation needs.
        history_len: frames kept in a snapshot's observation history.
        max_pooled_envs: cap on envs kept across tasks (each holds a MuJoCo
            model and a renderer); the least recently used tasks are closed.

    The baseline episode of a seed starts exactly as lerobot-eval starts it:
    LiberoEnv.reset with the seed's init state (hard reset, init state, 10
    no-op settle steps). Snapshots carry a LiberoSnapshot in `extra`, so a
    branch restores the controller goal, gripper action and warm start along
    with the MuJoCo state; a snapshot without one (e.g. built from a stored
    prefix) falls back to replaying reset + prefix, which is deterministic
    and checked against the recorded state.
    """

    action_dim = ACTION_DIM

    def __init__(self, episodes: LiberoEpisodes, env_factory: Callable[[int], Any], history_len: int = 16,
                 max_pooled_envs: int | None = 64):
        super().__init__(history_len=history_len, max_pooled_envs=max_pooled_envs)
        self.episodes = episodes
        self.env_factory = env_factory
        self._info: dict[int, dict[str, Any]] = {}

    # --- task metadata ----------------------------------------------------

    def task_info(self, task_id: int) -> dict[str, Any]:
        """Instruction and number of init states of a task (cached)."""
        if task_id not in self._info:
            env = self.env_factory(task_id)
            states = getattr(env, "_init_states", None)
            self._info[task_id] = {
                "instruction": str(getattr(env, "task_description", "")),
                "n_init_states": len(states) if states is not None else 0,
            }
            self._close_env(_Slot(env, None, task_id))  # type: ignore[arg-type]
        return self._info[task_id]

    def instruction(self, seed: int) -> str:
        return self.task_info(self.episodes.task_id(seed))["instruction"]

    # --- SimBrancher hooks ------------------------------------------------

    def env_key(self, seed: int) -> int:
        return self.episodes.task_id(seed)

    def _new_env_for(self, task_id: int) -> _Slot:
        env = self.env_factory(task_id)
        return _Slot(env, None, task_id)  # type: ignore[arg-type]

    def _close_env(self, slot: _Slot) -> None:
        close = getattr(slot.env, "close", None)
        if callable(close):
            close()

    def _task(self, seed: int) -> str:
        return self.instruction(seed)

    def _br(self, slot: _Slot) -> LiberoBrancher:
        if slot.brancher is None:
            slot.brancher = LiberoBrancher(unwrap_libero_control_env(slot.env))
        return slot.brancher

    def _obs(self, slot: _Slot, formatted: dict) -> Obs:
        return libero_obs(formatted, self.task_info(slot.task_id)["instruction"])

    def _reset(self, slot: _Slot, seed: int) -> Obs:
        info = self.task_info(slot.task_id)
        if self.episodes.task_id(seed) != slot.task_id:
            raise ValueError(f"seed {seed} belongs to task {self.episodes.task_id(seed)}, not {slot.task_id}")
        k = self.episodes.init_state_id(seed)
        if info["n_init_states"] and k >= info["n_init_states"]:
            raise ValueError(f"init state {k} out of range for {info['n_init_states']} states")
        # lerobot >= 0.7 reads init_state_id on reset (then advances it)
        slot.env.init_state_id = k
        formatted, _ = slot.env.reset(seed=0)
        slot.brancher = None  # a hard reset rebuilds the MuJoCo model
        return self._obs(slot, formatted)

    def _step(self, slot: _Slot, action: np.ndarray, render: bool) -> tuple[Obs | None, float, bool]:
        formatted, _r, _term, _trunc, info = slot.env.step(np.asarray(action, dtype=np.float64))
        success = bool(info.get("is_success", False))
        dense = self._dense(slot)
        return (self._obs(slot, formatted) if render else None), dense, success

    def _state(self, slot: _Slot) -> np.ndarray:
        return self._br(slot).sim_state()

    def _dense(self, slot: _Slot) -> float:
        """Fraction of the BDDL goal predicates satisfied (G_short), 0 if unavailable."""
        f = self._br(slot).predicate_fraction()
        return 0.0 if f is None else float(f)

    def _capture(self, slot: _Slot) -> dict[str, Any]:
        return {"libero": self._br(slot).snapshot()}

    def _restore(self, slot: _Slot, snap: Snapshot) -> None:
        saved = (snap.extra or {}).get("libero")
        if saved is None:
            super()._restore(slot, snap)
            return
        self._br(slot).restore(saved)
        self._check_state(slot, snap.state)

    # --- harness extras ---------------------------------------------------

    def bad_chunks(self, default_chunk: np.ndarray, obs: Obs) -> dict[str, np.ndarray]:
        """Deliberately bad chunks for delta end-effector actions.

        hold: zero arm deltas (stand still), the policy's gripper command kept.
        reverse: the policy's arm deltas negated (move the other way), gripper kept.
        """
        default = np.asarray(default_chunk, dtype=np.float64)
        hold = default.copy()
        hold[:, :GRIPPER_DIM] = 0.0
        reverse = default.copy()
        reverse[:, :GRIPPER_DIM] = -default[:, :GRIPPER_DIM]
        return {"hold": np.clip(hold, ACTION_LOW, ACTION_HIGH), "reverse": np.clip(reverse, ACTION_LOW, ACTION_HIGH)}

    def split_group(self, seed: int) -> int:
        """Anchors are split train / val / test within each task."""
        return self.episodes.task_id(seed)

    def describe(self) -> dict[str, Any]:
        return {"env": "libero", "episodes": self.episodes.describe()}


def lerobot_libero_factory(suite_name: str, camera_size: int = 256, control_mode: str = "relative",
                           is_libero_plus: bool = False) -> Callable[[int], Any]:
    """task_id -> lerobot LiberoEnv (needs LIBERO installed).

    camera_size 256 is the input shape pi05_libero_finetuned declares;
    lerobot's LiberoEnvConfig defaults to 360.
    """
    from lerobot.sim.integrations.libero import LiberoEnv, _get_suite

    suite = _get_suite(suite_name)

    def factory(task_id: int):
        return LiberoEnv(
            task_suite=suite, task_id=int(task_id), task_suite_name=suite_name,
            obs_type="pixels_agent_pos", observation_height=camera_size, observation_width=camera_size,
            init_states=True, n_envs=1, control_mode=control_mode, is_libero_plus=is_libero_plus,
        )

    factory.n_tasks = len(suite.tasks)  # type: ignore[attr-defined]
    return factory


# ---------------------------------------------------------------------------
# Policy adapter (lerobot chunking VLA, e.g. pi0.5)
# ---------------------------------------------------------------------------


class LerobotVLABatchPolicy:
    """envs.branching.BatchPolicy over a lerobot chunking VLA (pi0.5).

    One observation per decision (n_obs_steps = 1, chunk_start = 0); a chunk
    of `chunk_size` actions is sampled from flow-matching noise drawn with
    this adapter's own generator, so the policy's samples do not consume the
    global RNG (dream noise and perturbations stay aligned across runs).
    n_action_steps is the replanning period used by the harness and the
    closed loop (default 10), independent of the checkpoint's own value.

    The batch is what lerobot-eval feeds the policy for LIBERO:
    observation.images.image / image2 as float [B, 3, H, W] in [0, 1],
    observation.state [B, 8], and task (a list of instructions), then the
    policy's saved preprocessor (tokenizer, normalizer, device) and
    postprocessor (unnormalizer).
    """

    n_obs_steps = 1
    chunk_start = 0
    IMAGE_KEYS = {"pixels": "observation.images.image", "image2": "observation.images.image2"}

    def __init__(self, policy, preprocessor, postprocessor, device, n_action_steps: int = 10,
                 action_dim: int = ACTION_DIM):
        import torch

        self.policy, self.pre, self.post = policy, preprocessor, postprocessor
        self.device = torch.device(device)
        cfg = policy.config
        self.horizon = int(cfg.chunk_size)
        self.n_action_steps = int(n_action_steps)
        if not 0 < self.n_action_steps <= self.horizon:
            raise ValueError(f"n_action_steps {n_action_steps} must be in 1..{self.horizon}")
        self.action_dim = action_dim
        self.noise_dim = int(getattr(cfg, "max_action_dim", action_dim))
        self.generator = None
        self._last: Obs | None = None

    def reset(self, batch_size: int, seed: int) -> None:
        import torch

        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self._last = None

    def observe(self, obs: Obs) -> None:
        self._last = obs

    def _batch(self, obs: Obs, idx: np.ndarray, n: int) -> dict[str, Any]:
        import torch

        batch: dict[str, Any] = {}
        for src, key in self.IMAGE_KEYS.items():
            if src in obs:
                img = torch.from_numpy(np.ascontiguousarray(np.asarray(obs[src])[idx]))
                img = img.permute(0, 3, 1, 2).float() / 255.0
                batch[key] = img.repeat_interleave(n, dim=0)
        state = torch.as_tensor(np.asarray(obs["agent_pos"])[idx], dtype=torch.float32)
        batch["observation.state"] = state.repeat_interleave(n, dim=0)
        tasks = [str(t) for t in np.asarray(obs["task"]).reshape(-1)[idx]]
        batch["task"] = [t for t in tasks for _ in range(n)]
        return batch

    def sample_chunks(self, n: int = 1, rows: Sequence[int] | None = None) -> np.ndarray:
        import torch

        if self._last is None:
            raise RuntimeError("observe() before sample_chunks()")
        b_all = len(np.asarray(self._last["agent_pos"]))
        idx = np.arange(b_all) if rows is None else np.asarray(list(rows), dtype=np.int64)
        b = len(idx)
        batch = self.pre(self._batch(self._last, idx, n))
        noise = torch.randn(b * n, self.horizon, self.noise_dim, generator=self.generator,
                            device=self.device)
        with torch.inference_mode():
            act = self.policy.predict_action_chunk(batch, noise=noise)  # [B*n, T, A']
        t = act.shape[1]
        env = self.post(act.reshape(b * n * t, act.shape[-1]))
        env = env[..., :self.action_dim].float().reshape(b, n, t, self.action_dim)
        return env.cpu().numpy().astype(np.float64)


def load_vla_policy(policy_id: str, device, compile_model: bool = False):
    """A lerobot VLA checkpoint (e.g. lerobot/pi05_libero_finetuned) and its saved processors.

    compile_model defaults to False: torch.compile with max-autotune would
    recompile for every new batch size of the harness's continuations.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(policy_id)
    cfg.device = str(device)
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = compile_model
    policy = get_policy_class(cfg.type).from_pretrained(policy_id, config=cfg)
    policy.eval().to(device)
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=policy_id, preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    policy.processor_source = "pretrained"
    print(f"[policy] {policy_id} ({cfg.type}) processors=pretrained compile={compile_model}")
    return policy, pre, post
