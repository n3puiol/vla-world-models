"""Branch a LIBERO episode from a saved simulator state (REWARD_IMPL_PLAN 4.1).

`LiberoBrancher` snapshots the live LIBERO env, restores it later, executes a
candidate action chunk from the snapshot (frames, success, predicate
fraction), and lets a policy continue from the snapshot to the end of the
episode (Monte Carlo `G_out`).

What a snapshot holds, and why
------------------------------
LIBERO's own `ControlEnv.set_init_state` (used by lerobot on reset) restores
only `sim.get_state().flatten()`, i.e. `[time, qpos, qvel]`, then calls
`sim.forward()`. That is enough for an episode start but not for a branch
point in the middle of an episode, because robosuite keeps control state
outside MuJoCo:

- the OSC controller's `goal_ori` / `goal_pos`: with delta control, robosuite
  only updates `goal_ori` when the rotation delta is non-zero, so the previous
  goal carries over (robosuite 1.4 `controllers/osc.py::set_goal`);
- the Panda gripper's `current_action`, which integrates `sign(action)` at a
  fixed speed (`models/grippers/panda_gripper.py::format_action`);
- the env counters `timestep`, `cur_time` and `done` (the horizon check);
- MuJoCo's `qacc_warmstart` (solver warm start) and `ctrl`.

On robosuite 1.4.0 (Lift, Panda, OSC_POSE, CPU) restoring only the flattened
sim state made a 12-step continuation diverge from the original by up to 1.9
in qpos/qvel units; restoring the items above made it bit-identical. The
controller goal accounted for most of the gap and the gripper action for the
rest. See review/LIBERO_PREREQS.md.

Which env object to pass
------------------------
Pass LIBERO's `ControlEnv` / `OffScreenRenderEnv` (the object with
`.env`, `.step` returning a 4-tuple, and `.check_success`), or use
`LiberoBrancher.from_lerobot(...)` with a lerobot `LiberoEnv` or its vector
env. The brancher steps the LIBERO env directly, below the lerobot wrapper,
because lerobot 0.4.3's `LiberoEnv.step` calls `reset()` itself on
termination, which would destroy the branch.

Protocol
--------
The PushT track defines the `Brancher` protocol in `envs/branching.py`. That
file was not on this branch when this module was written, so the same method
names are used (`snapshot`, `restore`, `rollout`, `continue_with_policy`) and
the two should be reconciled when both land.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Controller attributes that hold state between policy steps. Copied when
# present; robosuite controllers differ in which ones they have.
_CONTROLLER_STATE_ATTRS = (
    "goal_pos",
    "goal_ori",
    "goal_qpos",
    "goal_vel",
    "goal_torque",
    "relative_ori",
    "ori_ref",
    "use_delta",
    "interpolator_pos",
    "interpolator_ori",
    # robosuite's "cached kinematics are stale" flag: True after run_controller,
    # so the next set_goal() runs update(), which calls sim.forward() once more.
    # Restored after the forced refresh so the step replays the same forwards.
    "new_update",
)
_ENV_COUNTER_ATTRS = ("timestep", "cur_time", "done")


@dataclass
class LiberoSnapshot:
    """Everything needed to resume a LIBERO episode bit for bit."""

    sim_state: np.ndarray
    qacc_warmstart: np.ndarray | None
    ctrl: np.ndarray | None
    controllers: list[dict[str, Any]]
    grippers: list[Any]
    counters: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class BranchResult:
    """Outcome of executing actions from a snapshot."""

    frames: list[np.ndarray]
    success: bool
    n_steps: int
    predicate_fraction: float | None
    predicate_fractions: list[float | None]
    steps_to_success: int | None
    final_snapshot: LiberoSnapshot
    observation: dict[str, Any] | None = None
    # True when the robosuite horizon ended the branch (env.done) before
    # max_steps or the end of the actions
    horizon_reached: bool = False


def _robots(robosuite_env) -> list:
    return list(getattr(robosuite_env, "robots", []) or [])


def _grippers_of(robot) -> list:
    g = getattr(robot, "gripper", None)
    if g is None:
        return []
    if isinstance(g, dict):  # bimanual robots keep one gripper per arm
        return [g[k] for k in sorted(g)]
    return [g]


def unwrap_libero_control_env(env) -> Any:
    """Return LIBERO's ControlEnv from a lerobot LiberoEnv or its vector env.

    Accepts a gymnasium SyncVectorEnv (lerobot 0.4.x, `.envs`), a lerobot
    >= 0.7 LocalVectorEnv (`._envs`, built lazily), a lerobot LiberoEnv
    (`._env`, built lazily in >= 0.7) or a ControlEnv itself.
    """
    if hasattr(env, "envs") and isinstance(env.envs, (list, tuple)):
        env = env.envs[0]
    elif hasattr(env, "_envs") and isinstance(env._envs, list):
        if not env._envs and hasattr(env, "_build"):
            env._build()
        env = env._envs[0]
    env = getattr(env, "unwrapped", env)
    if hasattr(env, "_env") and hasattr(env, "init_states"):  # lerobot LiberoEnv
        if env._env is None and hasattr(env, "_ensure_env"):
            env._ensure_env()
        env = env._env
    if not hasattr(env, "env") or not hasattr(env.env, "sim"):
        raise TypeError(
            f"expected a LIBERO ControlEnv (with .env.sim), got {type(env).__name__}"
        )
    return env


class LiberoBrancher:
    """Snapshot, restore and branch a LIBERO ControlEnv.

    Args:
        control_env: LIBERO ControlEnv / OffScreenRenderEnv.
        frame_key: Observation key recorded as frames (raw robosuite images
            are upside down; apply the same flip the WM preprocessing uses).
        obs_fn: Maps a raw LIBERO observation to what `policy` expects
            (e.g. a lerobot LiberoEnv's `_format_raw_obs` plus the policy
            preprocessors). Identity by default.
    """

    def __init__(
        self,
        control_env,
        frame_key: str = "agentview_image",
        obs_fn: Callable[[dict], Any] | None = None,
    ):
        self.env = control_env
        self.frame_key = frame_key
        self.obs_fn = obs_fn or (lambda obs: obs)

    @classmethod
    def from_lerobot(cls, env, **kwargs) -> LiberoBrancher:
        """Build from a lerobot LiberoEnv (or its vector env)."""
        inner = unwrap_libero_control_env(env)
        wrapper = env
        if hasattr(env, "envs") and isinstance(env.envs, (list, tuple)):
            wrapper = env.envs[0]
        elif hasattr(env, "_envs") and isinstance(env._envs, list) and env._envs:
            wrapper = env._envs[0]
        wrapper = getattr(wrapper, "unwrapped", wrapper)
        if "obs_fn" not in kwargs and hasattr(wrapper, "_format_raw_obs"):
            kwargs["obs_fn"] = wrapper._format_raw_obs
        return cls(inner, **kwargs)

    # ------------------------------------------------------------------ state
    @property
    def _rs(self):
        """The robosuite (BDDL problem) env inside the ControlEnv."""
        return self.env.env

    def sim_state(self) -> np.ndarray:
        return np.array(self._rs.sim.get_state().flatten(), copy=True)

    def snapshot(self, **meta) -> LiberoSnapshot:
        """Capture the current state. `meta` is stored as is (e.g. t, seed)."""
        rs = self._rs
        data = rs.sim.data
        controllers = []
        grippers = []
        for robot in _robots(rs):
            ctrl = getattr(robot, "controller", None)
            controllers.append(
                {a: copy.deepcopy(getattr(ctrl, a)) for a in _CONTROLLER_STATE_ATTRS if hasattr(ctrl, a)}
                if ctrl is not None
                else {}
            )
            grippers.append(
                [copy.deepcopy(getattr(g, "current_action", None)) for g in _grippers_of(robot)]
            )
        warm = getattr(data, "qacc_warmstart", None)
        ctrl_arr = getattr(data, "ctrl", None)
        return LiberoSnapshot(
            sim_state=self.sim_state(),
            qacc_warmstart=None if warm is None else np.array(warm, copy=True),
            ctrl=None if ctrl_arr is None else np.array(ctrl_arr, copy=True),
            controllers=controllers,
            grippers=grippers,
            counters={a: copy.deepcopy(getattr(rs, a)) for a in _ENV_COUNTER_ATTRS if hasattr(rs, a)},
            meta=dict(meta),
        )

    def restore(self, snap: LiberoSnapshot) -> dict:
        """Restore a snapshot and return the regenerated raw observation.

        Mirrors LIBERO's `regenerate_obs_from_state` (set state, forward,
        check_success, _post_process, refresh observables) and additionally
        restores the control state listed in the module docstring.
        """
        rs = self._rs
        sim = rs.sim
        sim.set_state_from_flattened(snap.sim_state)
        if snap.ctrl is not None and hasattr(sim.data, "ctrl"):
            sim.data.ctrl[:] = snap.ctrl
        sim.forward()

        for k, v in snap.counters.items():
            setattr(rs, k, copy.deepcopy(v))
        robots = _robots(rs)
        if len(robots) != len(snap.controllers):
            raise ValueError("snapshot was taken on an env with a different number of robots")
        for robot, ctrl_state, grip_state in zip(robots, snap.controllers, snap.grippers, strict=True):
            ctrl = getattr(robot, "controller", None)
            for a, v in ctrl_state.items():
                if a != "new_update":
                    setattr(ctrl, a, copy.deepcopy(v))
            for g, v in zip(_grippers_of(robot), grip_state, strict=True):
                if v is not None:
                    g.current_action = copy.deepcopy(v)
            if ctrl is not None and hasattr(ctrl, "update"):
                ctrl.update(force=True)  # refresh cached ee pose / jacobians from the sim
            if "new_update" in ctrl_state:
                ctrl.new_update = ctrl_state["new_update"]

        self.env.check_success()
        if hasattr(rs, "_post_process"):
            rs._post_process()
        if hasattr(rs, "_update_observables"):
            rs._update_observables(force=True)
        obs = rs._get_observations()
        # Last: mj_forward overwrites qacc_warmstart (MuJoCo 3.3), and both the
        # forward() above and robosuite 1.4's Controller.update(force=True)
        # call it. The next step's solver must start from the original warm start.
        if snap.qacc_warmstart is not None and hasattr(sim.data, "qacc_warmstart"):
            sim.data.qacc_warmstart[:] = snap.qacc_warmstart
        return obs

    # ------------------------------------------------------------- dense truth
    def predicate_fraction(self) -> float | None:
        """Fraction of BDDL goal predicates satisfied now (`G_short`).

        LIBERO's `_check_success` is the conjunction of `_eval_predicate` over
        `parsed_problem["goal_state"]`; this returns their mean instead. It is
        coarse: most LIBERO goals have one or two predicates, so the value is
        0/1 or 0/0.5/1. Returns None if the env does not expose the goal.
        """
        rs = self._rs
        problem = getattr(rs, "parsed_problem", None)
        if not problem or "goal_state" not in problem or not hasattr(rs, "_eval_predicate"):
            return None
        goal = problem["goal_state"]
        if not goal:
            return None
        return float(np.mean([bool(rs._eval_predicate(s)) for s in goal]))

    # --------------------------------------------------------------- branching
    def _step(self, action: np.ndarray) -> tuple[dict, bool]:
        obs, _, _, _ = self.env.step(np.asarray(action, dtype=np.float64))
        return obs, bool(self.env.check_success())

    def _horizon_reached(self) -> bool:
        """robosuite's own `done` flag (timestep >= horizon).

        Read from the env, not from step()'s return value: LIBERO replaces the
        returned `done` with `_check_success()` (bddl_base_domain.py `step`),
        while robosuite's `step` raises once `self.done` is set.
        """
        return bool(getattr(self._rs, "done", False))

    def _execute(
        self,
        snap: LiberoSnapshot,
        next_actions: Callable[[dict], np.ndarray],
        max_steps: int,
        record_frames: bool,
        stop_on_success: bool,
    ) -> BranchResult:
        obs = self.restore(snap)
        frames: list[np.ndarray] = []
        fractions: list[float | None] = []
        # The snapshot itself may already satisfy the goal (e.g. the end of a
        # successful candidate): that is success at step 0.
        success = bool(self.env.check_success())
        steps_to_success = 0 if success else None
        n = 0

        def finished() -> bool:
            return (success and stop_on_success) or self._horizon_reached()

        while n < max_steps and not finished():
            chunk = np.asarray(next_actions(obs), dtype=np.float64)
            if chunk.ndim == 1:
                chunk = chunk[None]
            if chunk.shape[0] == 0:
                break
            for a in chunk:
                if n >= max_steps or finished():
                    break
                obs, success = self._step(a)
                n += 1
                if record_frames and self.frame_key in obs:
                    frames.append(np.array(obs[self.frame_key], copy=True))
                fractions.append(self.predicate_fraction())
                if success and steps_to_success is None:
                    steps_to_success = n
        return BranchResult(
            frames=frames,
            success=steps_to_success is not None,
            n_steps=n,
            predicate_fraction=fractions[-1] if fractions else self.predicate_fraction(),
            predicate_fractions=fractions,
            steps_to_success=steps_to_success,
            final_snapshot=self.snapshot(**snap.meta),
            observation=obs,
            horizon_reached=self._horizon_reached(),
        )

    def rollout(
        self,
        snap: LiberoSnapshot,
        actions: Sequence[np.ndarray] | np.ndarray,
        record_frames: bool = True,
        stop_on_success: bool = False,
    ) -> BranchResult:
        """Execute a fixed action chunk [k, 7] open loop from `snap`.

        Stops early at the robosuite horizon (`horizon_reached`), and at a
        success if `stop_on_success`. `success` is True if the goal held at
        any point, including in the snapshot itself (`steps_to_success=0`).
        """
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2:
            raise ValueError(f"actions must be [k, action_dim], got shape {actions.shape}")
        pending = [actions]

        def next_actions(_obs):
            return pending.pop() if pending else np.zeros((0, actions.shape[1]))

        return self._execute(snap, next_actions, len(actions), record_frames, stop_on_success)

    def continue_with_policy(
        self,
        snap: LiberoSnapshot,
        policy: Callable[[Any], np.ndarray],
        max_steps: int,
        record_frames: bool = False,
    ) -> BranchResult:
        """Let `policy` act from `snap` until success or `max_steps` steps.

        `policy(obs_fn(raw_obs))` returns one action [7] or a chunk [k, 7]
        that is executed open loop before the next query. If `policy` has a
        `reset()` method it is called first (pi0.5's action queue must not
        leak across branches). Stops at the first success, including a
        snapshot that is already a success (0 steps, `steps_to_success=0`),
        and at the robosuite horizon (`horizon_reached`). Call it M times
        for a Monte Carlo `G_out`; the policy's own noise gives the spread.
        """
        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset()
        return self._execute(
            snap,
            lambda obs: policy(self.obs_fn(obs)),
            max_steps,
            record_frames,
            stop_on_success=True,
        )

    # ------------------------------------------------------------ determinism
    def assert_deterministic(
        self,
        snap: LiberoSnapshot,
        actions: Sequence[np.ndarray] | np.ndarray | None = None,
        atol: float = 0.0,
    ) -> None:
        """Restore `snap` and check the sim state equals it; with `actions`,
        also execute them twice from `snap` and check the end states match.

        Raises AssertionError with the max abs difference otherwise.
        """
        self.restore(snap)
        got = self.sim_state()
        if got.shape != snap.sim_state.shape or not np.allclose(got, snap.sim_state, rtol=0.0, atol=atol):
            diff = np.abs(got - snap.sim_state).max() if got.shape == snap.sim_state.shape else float("inf")
            raise AssertionError(f"restore is not exact: max |diff| = {diff:.3e}")
        if actions is None:
            return
        a = self.rollout(snap, actions, record_frames=False).final_snapshot.sim_state
        b = self.rollout(snap, actions, record_frames=False).final_snapshot.sim_state
        if not np.allclose(a, b, rtol=0.0, atol=atol):
            raise AssertionError(
                f"branch is not deterministic: max |diff| = {np.abs(a - b).max():.3e}"
            )
        self.restore(snap)
