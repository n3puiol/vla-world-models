# LIBERO prerequisites (REWARD_IMPL_PLAN Phase 0.5 and 4.1)

Date: 2026-12-14. Branch `feat/libero-prereqs`.

Files:

- `models/predictor.py`: `encode_video_history()` (new) and the `video_features` argument of `dream()`.
- `envs/libero_branching.py` (new): `LiberoBrancher`, `LiberoSnapshot`, `BranchResult`, `unwrap_libero_control_env`.
- `data/libero/vla/init_states.py` (new): pick and set the LIBERO init state of a lerobot env, for lerobot 0.4.x and >= 0.7.
- `data/libero/vla/construct_perturbed_lerobot_dataset.py`: episodes cycle through the init states and record `init_state_id`.
- `tests/test_libero_prereqs.py` (new): 20 tests.

## 1. `dream()` on video-conditioned checkpoints

`Predictor.encode_video_history(history_images)` runs the frozen video encoder (V-JEPA 2 or DINOv3) on the first `h` history frames, which is exactly what `predict_future` and training feed to the DiT. Call it once per decision on the real frames and pass the result to every `dream()` call as `video_features`. A batch of 1 is expanded across the B candidates; a batch of B is used as is.

- Video checkpoint without `video_features`: `NotImplementedError`, as before.
- VAE-only checkpoint with `video_features`: `ValueError` (nothing is silently ignored).
- VAE-only checkpoint without `video_features`: the code path is unchanged; `tests/test_model.py` and `tests/test_legacy_equivalence.py` pass.

`scripts/refinement.py` is not changed here. To use a LIBERO checkpoint in the closed loop, `Dreamer` needs to compute `encode_video_history(history_images)` next to `encode_history` and pass `video_features=` in `Dreamer.dream`. The features do not depend on actions, so they can be cached per decision. Done in `feat/libero-integration`: `Dreamer.set_video_history()` (`review/LIBERO_INTEGRATION.md`, section 3).

## 2. `LiberoBrancher`

Methods follow the names the PushT track planned for `envs/branching.py` (`snapshot`, `restore`, `rollout`, `continue_with_policy`, plus `assert_deterministic` and `predicate_fraction`). `envs/branching.py` was not on this branch, so there is no shared base class yet, and there is no `envs/__init__.py` (the namespace package imports fine and avoids a conflict with the PushT branch). The Robometer track codes its T1 gate against a higher-level interface (`anchors()`, `candidates(anchor)`, `branch(anchor, chunk)` with `.frames`, `.g_out`, `.g_short`); a thin adapter over `LiberoBrancher` provides that once both land.

### Restoring only the MuJoCo state is not enough

LIBERO's `ControlEnv.set_init_state` (what lerobot calls on reset) restores `sim.get_state().flatten()`, which is `[time, qpos, qvel]`, then calls `sim.forward()`. That is fine at the start of an episode, but in the middle of one, robosuite keeps control state outside MuJoCo:

| State | Where | Effect if not restored |
|---|---|---|
| OSC `goal_ori`, `goal_pos` | `controllers/osc.py::set_goal` updates `goal_ori` only when the rotation delta is non-zero | the arm turns back toward a stale orientation goal |
| Gripper `current_action` | `models/grippers/panda_gripper.py::format_action` integrates `sign(action)` | the gripper opens or closes at the wrong point |
| `timestep`, `cur_time`, `done` | robosuite `base.py` | wrong horizon handling |
| `qacc_warmstart`, `ctrl` | MuJoCo data | solver starts from a different guess (rounding-level drift) |

`LiberoBrancher.snapshot()` stores all of the above, and `restore()` writes it back. It runs the rest of LIBERO's `regenerate_obs_from_state` (`check_success`, `_post_process`, observables refresh). Two details matter for bit-exactness:

- `mj_forward` overwrites `qacc_warmstart`, and both `sim.forward()` and robosuite 1.4's `Controller.update(force=True)` call it, so the warm start is written last.
- The controller's `new_update` flag is part of the snapshot. It is True after `run_controller`, so the next `set_goal()` runs one more `sim.forward()`. `update(force=True)` clears the flag, so `restore()` sets it back afterwards; otherwise the restored step skips that forward and drifts by about 1e-16.

Measured on CPU (robosuite 1.4.0, MuJoCo 3.3.3). The max abs difference in the flattened state is measured after a 12 or 16 step continuation from the snapshot, compared with the original continuation:

| Setup | sim state only (LIBERO `set_init_state`) | `LiberoBrancher` |
|---|---|---|
| robosuite Lift, Panda, OSC_POSE, 12 steps | 1.9 | 0.0 |
| LIBERO-10 task 0, init state 3, 16 steps | 1.32 | 0.0 (5.6e-14 without the warm start, 1.2e-16 without `new_update`) |

In the Lift run, the controller goal accounted for most of the gap (1.0 when only it was left out) and the gripper action for the rest (0.027). The warm start mattered only on LIBERO, at rounding level.

### Stepping below the lerobot wrapper

The brancher steps LIBERO's `ControlEnv` directly. lerobot 0.4.3's `LiberoEnv.step` calls `self.reset()` on termination, which would destroy a branch. `LiberoBrancher.from_lerobot(env)` unwraps a lerobot `LiberoEnv`, a 0.4.x `SyncVectorEnv` or a >= 0.7 `LocalVectorEnv`, and uses the wrapper's `_format_raw_obs` as `obs_fn`, so the policy sees lerobot's observation format. The policy pre-processors still have to be composed into `obs_fn` by the caller.

`continue_with_policy(snap, policy, max_steps)` restores the snapshot, calls `policy.reset()` if there is one (pi0.5's action queue must not leak across branches), runs until success, `max_steps` or the robosuite horizon, and returns `success`, `steps_to_success`, the final predicate fraction and optionally frames. A snapshot that is already a success returns at once with `steps_to_success=0`. Both `rollout` and `continue_with_policy` stop when robosuite's own `env.done` flag is set (`horizon_reached`), because LIBERO returns success as `done` while robosuite raises on a step after the horizon. Run it M times for the Monte Carlo `G_out`.

Frames are the raw `agentview_image` (`frame_key`). LIBERO renders them upside down; apply the same flip as the WM preprocessing.

### Dense short-horizon truth (`G_short`)

`predicate_fraction()` is the mean of `_eval_predicate` over `parsed_problem["goal_state"]`, the same predicates whose conjunction is `_check_success`. This works on LIBERO. On LIBERO-10 task 0, placing one of the two cans in the basket gives 0.5 and `check_success() == False`. It is coarse, though. In the BDDL goal sections (counted with grep), LIBERO-10 has 8 tasks with 2 predicates, 1 with 3 and 1 with 1. LIBERO-Spatial, -Object and -Goal have one predicate per task, so there `G_short` equals success and carries no extra signal. For a denser signal on those suites, use the alternative in REWARD_IMPL_PLAN (a shaped object-to-region distance); it is not implemented here.

## 3. Init-state bug

Confirmed from the lerobot source (cloned at the tags):

- **v0.4.3** `src/lerobot/envs/libero.py`: `LiberoEnv.__init__` sets `self._init_state_id = self.episode_index` (line 148) and `reset()` uses `self._init_states[self._init_state_id]` (line 298) without ever changing it. `_make_env_fns` builds sub-envs with `episode_index in range(n_envs)` (line 381). With `n_envs=1` every reset of every env uses init state 0.
- **v0.7.1** `src/lerobot/sim/integrations/libero.py`: `self._reset_stride = n_envs` (line 209), `self.init_state_id = self.episode_index` (211), and `reset()` uses `init_state_id % len(...)`, then adds the stride (381-382). A persistent `n_envs=1` env now cycles 0, 1, 2, .... But `construct_perturbed_lerobot_dataset.py` and `generate_episode.py` build a fresh env for every episode, so under 0.7.1 every episode still starts from state 0.

Fix: `data/libero/vla/init_states.py` sets the id on the built env before its first reset. It sets `init_state_id` (0.7.x) or `_init_state_id` (0.4.x), and `episode_index`. It reaches the env through `.envs` (0.4.x `SyncVectorEnv`) or `._envs` (0.7.x `LocalVectorEnv`, built lazily without a reset). `construct_perturbed_lerobot_dataset.py` keeps a per-task episode counter, uses `init_state_id = task_episode % n_init_states`, logs it, and stores it per frame in a new `init_state_id` feature. The script also imports `LiberoEnvConfig` (>= 0.5) with a fallback to the 0.4.x name `LiberoEnv`; its other lerobot imports exist unchanged in v0.7.1.

**Needed in files owned by the upgrade track:** `data/libero/vla/generate_episode.py` has the same bug (one `n_envs=1` env per call, so init state 0). Add an `--init_state_id` argument and call `init_states.set_vec_env_init_state(vec_env, k)` right after `make_env`. `episode_utils.py` needs no change for this. Done in `feat/libero-integration` (`review/LIBERO_INTEGRATION.md`, section 4).

## 4. Does the existing LIBERO failure dataset need regenerating?

`n3puiol/libero_failures_lerobot` has the `observation.images.primary` / `wrist` layout of this script. If it was built with this script (inferred from the code, not checked against the Hub data), then every episode of a task starts from the same init state 0. The `seed` passed to `reset` does not change that, because `set_init_state` overwrites the seeded placement. The dataset also has no `init_state_id` column.

- **Regenerate it** before using it for the Phase 5 value head, for anchors, or for anything split or stratified by init state. One start state per task gives no initial-scene diversity, and it overlaps with evaluation episodes that use init state 0.
- **WM training can keep it.** The perturbed transitions are still valid dynamics data. But do not treat it as covering the init-state distribution, and leave init state 0 out of any claim about held-out scenes.

Quick check on the Hub copy: compare the first `observation.images.primary` frame of several episodes of one task. If they are pixel-identical up to the policy's first action, the dataset has the bug.

## 5. What was verified and what was not

Verified (CPU, this machine):

- The full test suite: 75 passed when LIBERO is on the path, otherwise 74 passed and 1 skipped (the real-LIBERO test). This includes `tests/test_legacy_equivalence.py` and `tests/test_model.py`. `ruff check` is clean on the new files and the dataset script. `models/predictor.py` has the same 11 pre-existing lint findings as `main`, none in the changed lines.
- Video `dream()` on a tiny config with a stub video encoder (real V-JEPA weights not downloaded). It matches `predict_future` with the same noise (atol 1e-5), and the features change the output. Expansion across candidates matches explicit repetition. Action gradients are finite and non-zero with and without gradient checkpointing.
- `LiberoBrancher` on a stub simulator with robosuite-like hidden state, on a real robosuite 1.4.0 Lift env, and on a real LIBERO-10 env (LIBERO cloned from GitHub, run without a pip install from a scratch `LIBERO_CONFIG_PATH`). Rendering 128x128 `agentview_image` frames also works on macOS.
- Init-state semantics of both lerobot versions, reproduced with stubs that copy the 0.4.3 and 0.7.1 reset logic.

Not verified:

- The real V-JEPA 2 encoder through `encode_video_history`. It calls the same `_video_encoder` as `predict_future`, so a real checkpoint is still needed to see the gate pass.
- `construct_perturbed_lerobot_dataset.py` end to end. No lerobot install here, so neither lerobot version was imported, and no policy or env was run.
- `LiberoBrancher.from_lerobot` on a real lerobot `LiberoEnv` (stub wrappers only), and pi0.5 through `continue_with_policy`.
- LIBERO-Plus. lerobot 0.7.1 has a separate `libero_plus` integration and the LIBERO-Plus fork was not inspected. The brancher only needs `.env.sim`, `.env.robots` and `parsed_problem`, which it is expected to share.
- GPU / EGL rendering determinism. Physics was bit-exact on CPU; the observations depend only on the restored state.

## 6. What to run

1. Install LIBERO in the project env (the upgrade track pins lerobot >= 0.7.1 with the `libero` extra). Then make sure `~/.libero/config.yaml` exists. LIBERO's first import asks for a dataset path on stdin; answer `N`, or point `LIBERO_CONFIG_PATH` at a folder with a prepared `config.yaml`.
2. Run the real-simulator tests (they skip when robosuite or LIBERO is missing):

   ```bash
   uv run pytest tests/test_libero_prereqs.py -k real -rs
   ```

   robosuite 1.4.0 does not work with the newest MuJoCo (`get_joint_qpos_addr` asserts); MuJoCo 3.3.3 works.
3. One-episode determinism check with the real policy (CPU or GPU). Build the lerobot LIBERO env for `libero_10` task 0 with `n_envs=1`, reset it, and step pi0.5 for 40 steps. Then take `br = LiberoBrancher.from_lerobot(vec_env)` and `snap = br.snapshot()`, and step a 16-action chunk through `br.env.step` while recording `br.sim_state()`. Then call `br.rollout(snap, chunk)` and `br.assert_deterministic(snap, chunk)`, and check that the final state equals the recorded one exactly. If it only holds with a tolerance on GPU, pass `atol` and record the value.
4. Regenerate the failure dataset with the fixed script (section 4) before Phase 5.
