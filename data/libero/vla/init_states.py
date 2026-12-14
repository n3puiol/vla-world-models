"""Choose which LIBERO init state an episode starts from.

lerobot ties each LIBERO sub-env to `init_state_id = episode_index`, and
`make_env(n_envs=k)` builds sub-envs with `episode_index = 0..k-1`:

- lerobot 0.4.3 (`src/lerobot/envs/libero.py`): `_init_state_id` is set once
  in `__init__` and never changes, so every reset of a `n_envs=1` env uses
  init state 0.
- lerobot 0.7.1 (`src/lerobot/sim/integrations/libero.py`): `init_state_id`
  advances by `n_envs` after each reset. A persistent `n_envs=1` env therefore
  cycles 0, 1, 2, ..., but an env that is rebuilt for every episode (as
  `construct_perturbed_lerobot_dataset.py` and `generate_episode.py` do) still
  starts every episode from state 0.

`set_init_state_id` overrides the id on the built env before its first reset,
for either version, without depending on lerobot's private constructors.
No lerobot import here, so the helpers are testable without LIBERO.
"""

from __future__ import annotations

from typing import Any


def inner_libero_envs(vec_env: Any) -> list:
    """The LiberoEnv objects inside a lerobot vector env.

    Handles a gymnasium SyncVectorEnv (lerobot 0.4.x, `.envs`) and a lerobot
    >= 0.7 LocalVectorEnv (`._envs`, built lazily). Async vector envs run the
    envs in worker processes and are rejected.
    """
    envs = getattr(vec_env, "envs", None)
    if not isinstance(envs, (list, tuple)):
        envs = getattr(vec_env, "_envs", None)
        if isinstance(envs, list) and not envs and hasattr(vec_env, "_build"):
            vec_env._build()
            envs = vec_env._envs
    if not isinstance(envs, (list, tuple)) or not envs:
        raise TypeError(
            f"cannot reach the LIBERO envs inside {type(vec_env).__name__}; "
            "build it with use_async_envs=False"
        )
    out = [getattr(e, "unwrapped", e) for e in envs]
    for e in out:
        if not hasattr(e, "_init_states"):
            raise TypeError(f"{type(e).__name__} is not a lerobot LiberoEnv (no _init_states)")
    return out


def n_init_states(env: Any) -> int:
    """Number of init states of a lerobot LiberoEnv's task (50 for the standard suites)."""
    states = getattr(env, "_init_states", None)
    if states is None:
        raise ValueError("this LiberoEnv was built with init_states=False")
    return len(states)


def init_state_for_episode(task_episode: int, n_states: int) -> int:
    """Init state of the `task_episode`-th episode of one task: cycle through all states."""
    if n_states <= 0:
        raise ValueError(f"n_states must be positive, got {n_states}")
    return int(task_episode) % int(n_states)


def set_init_state_id(env: Any, init_state_id: int) -> None:
    """Make the next reset of a lerobot LiberoEnv start from `init_state_id`.

    Sets `init_state_id` (lerobot >= 0.7) and `_init_state_id` (0.4.x) when
    present, and `episode_index` for consistency. Call before the reset.
    """
    n = n_init_states(env)
    k = int(init_state_id)
    if not 0 <= k < n:
        raise ValueError(f"init_state_id {k} out of range for {n} init states")
    found = False
    for attr in ("init_state_id", "_init_state_id"):
        if hasattr(env, attr):
            setattr(env, attr, k)
            found = True
    if not found:
        raise TypeError(
            f"{type(env).__name__} has neither init_state_id nor _init_state_id; "
            "check the lerobot LiberoEnv source of the installed version"
        )
    if hasattr(env, "episode_index"):
        env.episode_index = k


def set_vec_env_init_state(vec_env: Any, init_state_id: int) -> int:
    """`set_init_state_id` on the single env of an `n_envs=1` vector env.

    Returns the task's number of init states.
    """
    envs = inner_libero_envs(vec_env)
    if len(envs) != 1:
        raise ValueError(f"expected an n_envs=1 vector env, got {len(envs)} envs")
    set_init_state_id(envs[0], init_state_id)
    return n_init_states(envs[0])
