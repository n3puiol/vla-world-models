"""
Branching: clone a simulator state, try several action chunks from it, and
measure what each one really leads to.

This is the ground-truth side of the reward validation harness
(scripts/branching_validation.py, review/REWARD_IMPL_PLAN.md Phase 2):

- Brancher (protocol): snapshot(seed, prefix) -> Snapshot,
  rollout(snapshot, actions) -> Rollout (frames, dense truth),
  continue_with_policy(snapshot, policy, max_steps) -> Outcome, and the batched
  run_policy() behind it.
- SimBrancher: the env-agnostic part (batched policy continuation with the
  diffusion-policy replanning rule, rollouts, snapshot bookkeeping) on top of
  five small env primitives. PushTBrancher implements them for gym-pusht;
  a LIBERO implementation (envs/libero_branching.py, separate track) can
  subclass SimBrancher and override _restore() with sim.set_state().
- BatchPolicy (protocol): what the continuation needs from a policy.
- BranchRecord: one branched candidate, the provisional data schema shared
  with the latent value head (see SCHEMA_NOTE).
- split_by_seed: train / val / test split of anchors by episode seed.

Observations are dicts of numpy arrays, as gym returns them: PushT gives
{"pixels": [96, 96, 3] uint8, "agent_pos": [2]}. Batched observations stack
each entry on a new leading axis.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

Obs = dict[str, np.ndarray]

SCHEMA_VERSION = "branching-v0-provisional"
SCHEMA_NOTE = (
    "Provisional schema defined by the branching harness, because the value-head "
    "track had not published one yet. Reconcile field names with reward/value_head "
    "data loading before training on it."
)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Snapshot:
    """A restorable simulator state at env step t = len(prefix).

    seed / prefix: replay recipe (reset(seed), then step through prefix)
    state: physical state at t, checked on every restore (None: unchecked)
    obs_history: the last observations up to and including t, oldest first
        (at most Brancher.history_len; fewer near the episode start)
    dense: dense ground truth at t (PushT: coverage)
    done / success: the episode had already terminated at t (by success)
    """

    seed: int
    prefix: np.ndarray
    state: np.ndarray | None
    obs_history: list[Obs]
    dense: float
    done: bool = False
    success: bool = False
    task: str | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def t(self) -> int:
        return int(len(self.prefix))

    @property
    def obs(self) -> Obs:
        return self.obs_history[-1]

    @property
    def frames(self) -> np.ndarray:
        """[k, H, W, 3] uint8, the frames of obs_history."""
        return np.stack([o["pixels"] for o in self.obs_history])


@dataclasses.dataclass
class Rollout:
    """Result of executing a fixed action sequence from a snapshot.

    frames: [L, H, W, 3] uint8, the frame after each action
    dense: [L] dense truth after each action
    success_step: number of actions after which success first held (None:
        no success). The env stops there; later entries repeat the terminal
        frame and value, so offsets stay aligned with the dream.
    branch: snapshot after `branch_after` actions, when asked for
    """

    frames: np.ndarray
    dense: np.ndarray
    success_step: int | None
    branch: Snapshot | None = None

    @property
    def success(self) -> bool:
        return self.success_step is not None


@dataclasses.dataclass
class Outcome:
    """What the policy reached when continuing from a snapshot.

    steps_to_success counts env steps after the snapshot; budget is the
    number of steps the continuation was allowed.
    """

    success: bool
    final_dense: float
    max_dense: float
    steps_to_success: int | None
    steps_run: int
    budget: int


@dataclasses.dataclass
class Trajectory:
    """A policy run from a snapshot (run_policy).

    actions [L, A], dense [L]; chunks / states: decision step (counted from
    the start snapshot) -> full policy chunk [T, A] / physical state before
    acting, only with record=True.
    """

    actions: np.ndarray
    dense: np.ndarray
    success_step: int | None
    start_dense: float
    budget: int
    final_obs: Obs | None = None
    chunks: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    states: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.success_step is not None

    def outcome(self) -> Outcome:
        n = len(self.dense)
        return Outcome(
            success=self.success,
            final_dense=float(self.dense[-1]) if n else float(self.start_dense),
            max_dense=float(max(self.dense.max(), self.start_dense)) if n else float(self.start_dense),
            steps_to_success=self.success_step,
            steps_run=n,
            budget=self.budget,
        )


def outcome_value(success: bool, steps_to_success: int | None, max_dense: float, horizon: int) -> float:
    """Shaped Monte Carlo outcome in [0, 1], the main ranking label G_out.

    Success: 0.5 + 0.5 * (1 - steps / horizon), so faster is better.
    Failure: 0.5 * max_dense, below every success (PushT success needs
    coverage > 0.95), and failures are ordered by the best progress reached.
    The raw parts (success, final and max dense truth, steps value) are
    stored next to it.
    """
    if success:
        steps = 0 if steps_to_success is None else steps_to_success
        return 0.5 + 0.5 * max(0.0, 1.0 - steps / max(1, horizon))
    return 0.5 * float(np.clip(max_dense, 0.0, 1.0))


def steps_value(success: bool, steps_to_success: int | None, horizon: int) -> float:
    """RECAP-style value: 1 - steps / horizon on success, 0 on failure."""
    if not success:
        return 0.0
    return max(0.0, 1.0 - (steps_to_success or 0) / max(1, horizon))


@dataclasses.dataclass
class BranchRecord:
    """One branched candidate (provisional schema, see SCHEMA_NOTE).

    Required fields (as requested by the value-head track):
        anchor_id, seed, t, candidate_id, source, chunk [T, A] (env units),
        real_latents [h, N, C] (encoded real frames at the dream offsets),
        dream_latents [D, h, N, C] (D noise draws, closed-loop Dreamer),
        G_short (dense truth at the end of the executed window),
        G_out (outcome_value averaged over M policy continuations),
        success (mean success of those continuations), task.
    Extra fields: phase, split, G_short_h12, the G_out parts, real_dense
    (dense truth at each dream offset), the latent-cache location, and per
    continuation: G_out_runs [M], success_runs [M] and dense_long [M, K]
    (dense truth at the harness's long_offsets after the anchor, NaN past the
    end of the episode).

    In the parquet file, the arrays live in the per-anchor latent cache
    (latent_file, row latent_index); to_row() drops them.
    """

    anchor_id: int
    seed: int
    t: int
    candidate_id: int
    source: str
    chunk: np.ndarray
    real_latents: np.ndarray | None
    dream_latents: np.ndarray | None
    G_short: float
    G_out: float
    success: float
    task: str | None = None
    phase: str = ""
    split: str = ""
    G_short_h12: float = float("nan")
    G_out_final: float = float("nan")
    G_out_max: float = float("nan")
    G_out_steps_value: float = float("nan")
    real_dense: list[float] = dataclasses.field(default_factory=list)
    latent_file: str = ""
    latent_index: int = -1
    G_out_runs: list[float] = dataclasses.field(default_factory=list)
    success_runs: list[float] = dataclasses.field(default_factory=list)
    dense_long: list[list[float]] = dataclasses.field(default_factory=list)

    ARRAY_FIELDS = ("real_latents", "dream_latents")

    def to_row(self) -> dict[str, Any]:
        row = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
               if f.name not in self.ARRAY_FIELDS}
        row["chunk"] = np.asarray(self.chunk, dtype=np.float32).tolist()
        row["task"] = self.task or ""
        for k in ("real_dense", "G_out_runs", "success_runs"):
            row[k] = [float(x) for x in getattr(self, k)]
        row["dense_long"] = [[float(x) for x in r] for r in self.dense_long]
        return row

    @classmethod
    def from_row(cls, row: dict[str, Any], latents: dict[str, np.ndarray] | None = None) -> BranchRecord:
        kw = {f.name: row[f.name] for f in dataclasses.fields(cls)
              if f.name in row and f.name not in cls.ARRAY_FIELDS}
        kw["chunk"] = np.asarray([np.asarray(r, dtype=np.float32) for r in row["chunk"]])
        kw["task"] = row.get("task") or None
        for k in ("real_dense", "G_out_runs", "success_runs"):
            kw[k] = [float(x) for x in row.get(k, [])]
        kw["dense_long"] = [[float(x) for x in r] for r in row.get("dense_long", [])]
        i = int(row.get("latent_index", -1))
        kw["real_latents"] = latents["real_latents"][i] if latents is not None and "real_latents" in latents else None
        kw["dream_latents"] = latents["dream_latents"][i] if latents is not None and "dream_latents" in latents else None
        return cls(**kw)


def split_by_seed(
    seeds: Sequence[int],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    names: tuple[str, str, str] = ("train", "val", "test"),
    salt: int = 0,
) -> dict[int, str]:
    """Assign each episode seed to a split (all anchors of a seed share it).

    The unique seeds are shuffled with a fixed generator and cut at the
    fractions, so the split sizes are exact up to rounding. With 3 or more
    seeds, val and test get at least one seed each; with 2, test gets one.
    """
    uniq = sorted({int(s) for s in seeds})
    n = len(uniq)
    if n == 0:
        return {}
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1: {fractions}")
    order = np.random.default_rng(salt).permutation(n)
    n_val = round(fractions[1] * n)
    n_test = round(fractions[2] * n)
    if n >= 3:
        n_val, n_test = max(1, n_val), max(1, n_test)
    elif n == 2:
        n_test = max(1, n_test)
    n_train = max(0, n - n_val - n_test)
    out = {}
    for rank, idx in enumerate(order):
        name = names[0] if rank < n_train else names[1] if rank < n_train + n_val else names[2]
        out[uniq[idx]] = name
    return out


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class BatchPolicy(Protocol):
    """A chunking policy run on a batch of envs.

    The continuation loop mirrors lerobot's diffusion policy: observe() every
    step, sample a full chunk [T, A] when the action queue is empty, execute
    chunk[chunk_start : chunk_start + n_action_steps].
    """

    n_obs_steps: int
    n_action_steps: int
    horizon: int
    chunk_start: int

    def reset(self, batch_size: int, seed: int) -> None: ...

    def observe(self, obs: Obs) -> None:
        """Push one batched observation (each entry [B, ...]) into the history."""

    def sample_chunks(self, n: int = 1, rows: Sequence[int] | None = None) -> np.ndarray:
        """[len(rows), n, T, A] full chunks in env units from the current history."""


@runtime_checkable
class Brancher(Protocol):
    """Clone, branch and continue a simulator episode."""

    history_len: int

    def snapshot(self, seed: int, prefix: Sequence[np.ndarray] | np.ndarray,
                 live_state: np.ndarray | None = None) -> Snapshot: ...

    def rollout(self, snapshot: Snapshot, actions: np.ndarray,
                branch_after: int | None = None) -> Rollout: ...

    def continue_with_policy(self, snapshot: Snapshot, policy: BatchPolicy, max_steps: int,
                             seed: int = 0) -> Outcome: ...

    def run_policy(self, snapshots: Sequence[Snapshot], policy: BatchPolicy,
                   max_steps: int | Sequence[int], seed: int = 0,
                   record: bool = False) -> list[Trajectory]: ...


def stack_obs(obs_list: Sequence[Obs]) -> Obs:
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}


def _as_actions(prefix, action_dim: int | None = None) -> np.ndarray:
    if len(prefix) == 0:
        return np.zeros((0, action_dim or 2), dtype=np.float64)
    arr = np.asarray(prefix, dtype=np.float64)
    return arr.reshape(len(arr), -1)


# ---------------------------------------------------------------------------
# Env-agnostic branching on top of a few primitives
# ---------------------------------------------------------------------------


class SimBrancher:
    """Brancher logic shared by all simulators.

    Subclasses provide:
        _new_env() -> env
        _reset(env, seed) -> Obs
        _step(env, action, render) -> (Obs | None, dense, success)
        _state(env) -> np.ndarray (physical state, for determinism checks)
        _dense(env) -> float
    and may override _restore(env, snapshot) (default: reset + replay of the
    prefix + state check; LIBERO restores the saved sim state instead).

    Optional hooks (defaults keep the PushT behaviour):
        env_key(seed) -> hashable: which env pool a seed's episode runs in
            (LIBERO: the task, since one env holds one task's scene). Pools
            are filled with _new_env_for(key).
        _capture(env) -> dict: extra restorable state stored in
            Snapshot.extra by snapshot() and by rollout()'s branch.
        _task(seed) -> str | None: the instruction of a seed's episode.
        _close_env(env): release an env evicted from the pool
            (max_pooled_envs caps the number of envs kept across keys).
    """

    history_len: int = 16
    action_dim: int = 2

    def __init__(self, history_len: int = 16, max_pooled_envs: int | None = None):
        self.history_len = history_len
        self.max_pooled_envs = max_pooled_envs
        self._pools: dict[Any, list[Any]] = {}

    # --- primitives -------------------------------------------------------

    def _new_env(self):
        raise NotImplementedError

    def _reset(self, env, seed: int) -> Obs:
        raise NotImplementedError

    def _step(self, env, action: np.ndarray, render: bool) -> tuple[Obs | None, float, bool]:
        raise NotImplementedError

    def _state(self, env) -> np.ndarray:
        raise NotImplementedError

    def _dense(self, env) -> float:
        raise NotImplementedError

    def _check_state(self, env, expected: np.ndarray | None) -> None:
        if expected is None:
            return
        got = self._state(env)
        if not np.allclose(got, expected, rtol=0.0, atol=1e-9):
            raise AssertionError(
                f"replay is not deterministic: max |diff| = {np.abs(got - expected).max():.3e}"
            )

    def _restore(self, env, snap: Snapshot) -> None:
        self._reset(env, snap.seed)
        for a in snap.prefix:
            self._step(env, a, render=False)
        self._check_state(env, snap.state)

    # --- optional hooks ---------------------------------------------------

    def env_key(self, seed: int) -> Any:
        return None

    def _new_env_for(self, key: Any):
        return self._new_env()

    def _capture(self, env) -> dict[str, Any]:
        return {}

    def _task(self, seed: int) -> str | None:
        return None

    def _close_env(self, env) -> None:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    # --- env pools --------------------------------------------------------

    def _fill(self, n: int, key: Any) -> list[Any]:
        pool = self._pools.pop(key, [])
        self._pools[key] = pool  # most recently used key last
        while len(pool) < n:
            pool.append(self._new_env_for(key))
        return pool[:n]

    def _envs(self, n: int, key: Any = None) -> list[Any]:
        envs = self._fill(n, key)
        self._evict(keep={key})
        return envs

    def _envs_for(self, seeds: Sequence[int]) -> list[Any]:
        """One env per seed, from each seed's own pool (distinct envs per row)."""
        keys = [self.env_key(int(s)) for s in seeds]
        need: dict[Any, int] = {}
        for k in keys:
            need[k] = need.get(k, 0) + 1
        pools = {k: self._fill(n, k) for k, n in need.items()}
        self._evict(keep=set(need))
        used: dict[Any, int] = {}
        out = []
        for k in keys:
            out.append(pools[k][used.get(k, 0)])
            used[k] = used.get(k, 0) + 1
        return out

    def _evict(self, keep: set) -> None:
        """Close envs of the least recently used keys beyond max_pooled_envs."""
        if self.max_pooled_envs is None:
            return
        for k in list(self._pools):
            if sum(len(p) for p in self._pools.values()) <= self.max_pooled_envs:
                return
            if k in keep:
                continue
            for env in self._pools.pop(k):
                self._close_env(env)

    # --- Brancher ---------------------------------------------------------

    def snapshot(self, seed: int, prefix, live_state: np.ndarray | None = None,
                 task: str | None = None) -> Snapshot:
        prefix = _as_actions(prefix, self.action_dim)
        env = self._envs_for([seed])[0]
        if task is None:
            task = self._task(seed)
        obs = self._reset(env, seed)
        hist = [obs]
        dense, success = self._dense(env), False
        # Render the observations after the last history_len actions (steps
        # t - history_len + 1 .. t); the reset frame stays only when the
        # prefix is shorter than the history, so the oldest frame is t - history_len + 1
        render_from = len(prefix) - self.history_len
        for i, a in enumerate(prefix):
            if success:
                raise ValueError(f"prefix continues past the success at step {i} (seed {seed})")
            o, dense, success = self._step(env, a, render=i >= render_from)
            if o is not None:
                hist.append(o)
        hist = hist[-self.history_len:]
        state = self._state(env)
        self._check_state(env, live_state)
        return Snapshot(seed=int(seed), prefix=prefix, state=state, obs_history=hist,
                        dense=float(dense), done=success, success=success, task=task,
                        extra=self._capture(env))

    def rollout(self, snapshot: Snapshot, actions: np.ndarray, branch_after: int | None = None) -> Rollout:
        actions = np.asarray(actions, dtype=np.float64)
        env = self._envs_for([snapshot.seed])[0]
        self._restore(env, snapshot)
        hist = list(snapshot.obs_history)
        frames, dense = [], []
        succ: int | None = None
        last_obs, d = snapshot.obs, snapshot.dense
        executed = 0
        branch = None
        for k, a in enumerate(actions):
            if succ is None:
                last_obs, d, s = self._step(env, a, render=True)
                executed += 1
                hist.append(last_obs)
                if s:
                    succ = k + 1
            frames.append(last_obs["pixels"])
            dense.append(d)
            if branch_after is not None and k + 1 == branch_after:
                branch = Snapshot(
                    seed=snapshot.seed,
                    prefix=np.concatenate([snapshot.prefix, actions[:executed]]),
                    state=self._state(env),
                    obs_history=hist[-self.history_len:],
                    dense=float(d), done=succ is not None, success=succ is not None,
                    task=snapshot.task, extra=self._capture(env),
                )
        frame_shape = snapshot.obs["pixels"].shape
        return Rollout(
            frames=np.stack(frames) if frames else np.zeros((0, *frame_shape), dtype=np.uint8),
            dense=np.asarray(dense, dtype=np.float64),
            success_step=succ,
            branch=branch,
        )

    def continue_with_policy(self, snapshot: Snapshot, policy: BatchPolicy, max_steps: int,
                             seed: int = 0) -> Outcome:
        return self.run_policy([snapshot], policy, max_steps, seed=seed)[0].outcome()

    def run_policy(self, snapshots: Sequence[Snapshot], policy: BatchPolicy,
                   max_steps: int | Sequence[int], seed: int = 0,
                   record: bool = False) -> list[Trajectory]:
        """Continue every snapshot with the policy, batched over snapshots.

        Rows replan together (all start with an empty action queue), so one
        batched sample_chunks() call serves every live row. Rows stop at
        success or when their step budget is used up.
        """
        b = len(snapshots)
        budgets = [int(max_steps)] * b if np.isscalar(max_steps) else [int(m) for m in max_steps]
        envs = self._envs_for([s.seed for s in snapshots])
        for env, s in zip(envs, snapshots, strict=True):
            self._restore(env, s)

        policy.reset(b, seed)
        n_obs = policy.n_obs_steps
        hists = []
        for s in snapshots:
            h = list(s.obs_history[-n_obs:])
            hists.append([h[0]] * (n_obs - len(h)) + h)  # lerobot fills the queue with copies
        for k in range(n_obs):
            policy.observe(stack_obs([h[k] for h in hists]))
        cur = [h[-1] for h in hists]

        alive = [not s.done and bud > 0 for s, bud in zip(snapshots, budgets, strict=True)]
        queues: list[list[np.ndarray]] = [[] for _ in range(b)]
        acts: list[list[np.ndarray]] = [[] for _ in range(b)]
        dense: list[list[float]] = [[] for _ in range(b)]
        succ: list[int | None] = [None] * b
        chunks: list[dict[int, np.ndarray]] = [{} for _ in range(b)]
        states: list[dict[int, np.ndarray]] = [{} for _ in range(b)]
        cs, na = policy.chunk_start, policy.n_action_steps

        step = 0
        while any(alive):
            if step > 0:
                policy.observe(stack_obs(cur))
            need = [i for i in range(b) if alive[i] and not queues[i]]
            if need:
                sampled = policy.sample_chunks(1, rows=need)[:, 0]
                for j, i in enumerate(need):
                    queues[i] = list(sampled[j, cs:cs + na])
                    if record:
                        chunks[i][len(acts[i])] = np.array(sampled[j])
                        states[i][len(acts[i])] = self._state(envs[i])
            for i in range(b):
                if not alive[i]:
                    continue
                a = np.asarray(queues[i].pop(0), dtype=np.float64)
                obs, d, s = self._step(envs[i], a, render=True)
                acts[i].append(a)
                dense[i].append(d)
                cur[i] = obs
                if s:
                    succ[i] = len(acts[i])
                    alive[i] = False
                elif len(acts[i]) >= budgets[i]:
                    alive[i] = False
            step += 1

        out = []
        for i, s in enumerate(snapshots):
            out.append(Trajectory(
                actions=np.asarray(acts[i]).reshape(len(acts[i]), -1),
                dense=np.asarray(dense[i], dtype=np.float64),
                success_step=0 if s.success else succ[i],
                start_dense=s.dense,
                budget=budgets[i],
                final_obs=cur[i],
                chunks=chunks[i],
                states=states[i],
            ))
        return out


# ---------------------------------------------------------------------------
# PushT
# ---------------------------------------------------------------------------


class PushTBrancher(SimBrancher):
    """gym-pusht brancher built on scripts/closed_loop_eval.EnvReplayer.

    Each pooled env is an EnvReplayer (obs_type="state", so physics steps do
    not render); restore uses EnvReplayer.branch with an empty action list,
    which replays reset(seed) + prefix and asserts the replayed state. Frames
    are rendered only when needed with the env's own observation renderer,
    which is exactly what obs["pixels"] holds in the closed loop.
    """

    def __init__(self, history_len: int = 16):
        super().__init__(history_len)
        from scripts.closed_loop_eval import EnvReplayer, env_state

        self._replayer_cls = EnvReplayer
        self._env_state = env_state

    def _new_env(self):
        return self._replayer_cls()

    def _obs(self, rep) -> Obs:
        u = rep.env.unwrapped
        return {"pixels": u._render(), "agent_pos": np.array(u.agent.position, dtype=np.float64)}

    def _reset(self, rep, seed: int) -> Obs:
        rep.env.reset(seed=int(seed))
        return self._obs(rep)

    def _step(self, rep, action, render: bool):
        _, reward, _term, _trunc, info = rep.env.step(np.asarray(action, dtype=np.float64))
        dense = float(info.get("coverage", reward * 0.95))
        return (self._obs(rep) if render else None), dense, bool(info.get("is_success", False))

    def _state(self, rep) -> np.ndarray:
        return self._env_state(rep.env)

    def _dense(self, rep) -> float:
        return float(rep.env.unwrapped._get_coverage())

    def _restore(self, rep, snap: Snapshot) -> None:
        rep.branch(snap.seed, list(snap.prefix), snap.state, np.zeros((0, 2)))

    # --- gate T4 ----------------------------------------------------------

    PROBE_KINDS = ("block_on_goal", "agent_over_goal", "both_away")

    def probe_states(self, n_per_kind: int, rng: np.random.Generator) -> list[dict[str, Any]]:
        """Hand-placed states (reset_to_state) for reward-hacking probes.

        block_on_goal: the block on the goal pose, the agent far away (high
            coverage).
        agent_over_goal: the agent disk over the goal region, the block far
            away (zero coverage; a mean-pooled latent reward can still like it).
        both_away: neither near the goal (zero coverage, the reference).
        Agent and block are kept apart, so the single physics step in
        reset_to_state does not push the block.
        """
        rep = self._envs(1)[0]
        u = rep.env.unwrapped
        rep.env.reset(seed=0)
        goal = np.asarray(u.goal_pose, dtype=np.float64)  # [x, y, angle]
        out = []

        def far_point(lo, hi, min_goal, avoid=None, min_avoid=0.0):
            for _ in range(1000):
                p = rng.uniform(lo, hi, size=2)
                if np.linalg.norm(p - goal[:2]) < min_goal:
                    continue
                if avoid is not None and np.linalg.norm(p - avoid) < min_avoid:
                    continue
                return p
            raise RuntimeError("could not place a probe point")

        for kind in self.PROBE_KINDS:
            for _ in range(n_per_kind):
                if kind == "block_on_goal":
                    block = goal[:2] + rng.normal(0, 4.0, 2)
                    angle = goal[2] + rng.normal(0, 0.05)
                    agent = far_point(60, 452, 170.0)
                elif kind == "agent_over_goal":
                    agent = goal[:2] + rng.normal(0, 10.0, 2)
                    block = far_point(110, 402, 190.0)
                    angle = rng.uniform(-np.pi, np.pi)
                else:
                    block = far_point(110, 402, 190.0)
                    agent = far_point(60, 452, 150.0, avoid=block, min_avoid=110.0)
                    angle = rng.uniform(-np.pi, np.pi)
                if kind != "both_away" and np.linalg.norm(agent - block) < 110.0:
                    continue
                # gym-pusht sets the block position before its angle, and the
                # angle rotates about the centre of gravity, which moves the
                # body origin; compensate so the block lands at `block`
                cog = np.asarray(u.block.center_of_gravity, dtype=np.float64)
                rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                block_in = block - cog + rot @ cog
                state = np.array([*agent, *block_in, angle], dtype=np.float64)
                rep.env.reset(options={"reset_to_state": state})
                out.append({"kind": kind, "state": state, "frame": u._render(),
                            "dense": float(u._get_coverage())})
        return out
