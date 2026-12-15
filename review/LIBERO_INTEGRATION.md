# LIBERO integration of the hybrid-reward pipeline

Date: 2026-12-14. Branch `feat/libero-integration`, into `feat/diffusion-policy-vla-review`.

This takes the PushT pipeline (branching harness, value head, closed loop) to LIBERO with pi0.5, so it can run as soon as a GPU is available. Nothing here ran on a GPU. Section 5 lists what was checked on CPU and what was not.

## 1. Files

| File | Change |
|---|---|
| `envs/branching.py` | `SimBrancher` gains optional hooks with PushT-preserving defaults: env pools keyed by `env_key(seed)` (LIBERO: one pool per task), a cap on pooled envs (`max_pooled_envs`, least recently used tasks closed), `_capture()` for extra restorable state in `Snapshot.extra`, and `_task(seed)`. |
| `envs/libero_harness.py` (new) | `LiberoEpisodes` (seed to task and init state), `LiberoSimBrancher` (the harness's brancher on lerobot's own `LiberoEnv`), LIBERO bad chunks, `LerobotVLABatchPolicy` (pi0.5 as a `BatchPolicy`), `load_vla_policy`, `check_world_model_norm_stats`. |
| `scripts/branching_validation.py` | `--env libero` for `generate` and `evaluate`. `WorldModel.condition()` adds video features. Splits are made within each task, and shards process their anchors task by task. The instruction goes into the gradient gate's reward context. The LIBERO settings are stored in `meta.json` (`libero`) and the fingerprint. |
| `scripts/refinement.py` | `Dreamer.set_video_history()` and `Dreamer.video_features`; `dream()` passes them to video-conditioned world models. |
| `scripts/closed_loop_eval.py` | Calls `set_video_history(fb.history())` once per decision when the world model is video-conditioned. |
| `scripts/libero_closed_loop.py` (new) | Closed loop on LIBERO with pi0.5: the 8 conditions of `refine()`, value-head reward conditioned on the instruction, an oracle through `LiberoBrancher`, and `results.json` in the layout `analyze_closed_loop.py` reads. |
| `configs/libero_v2.yaml` (new) | LIBERO world-model retrain with the review fixes that apply. |
| `configs/reward/libero_head.yaml` | `data.frame_indices: auto` (was `null`, which the trainer rejects next to a harness `meta.json`). |
| `data/libero/vla/generate_episode.py` | Init-state fix: `--init_state_id`, default `seed % n_init_states`. |
| `data/libero/vla/construct_perturbed_lerobot_dataset.py` | Imports `LiberoEnvConfig` directly (the 0.4.x `LiberoEnv` fallback is gone); `--init_state_offset`. |
| `slurm/a100/common_libero.sh`, `20_*` to `28_*`, `submit_libero_pipeline.sh` (new) | LIBERO jobs, SMOKE path, README section 9. `10_*` and `11_*` read `FAILURE_REPO`. |
| `tests/test_libero_harness.py`, `tests/test_libero_scripts.py` (new) | 22 tests. `tests/test_lerobot_api.py` no longer lists `LiberoEnv` as pending. |

## 2. The LIBERO brancher in the harness

`LiberoSimBrancher` subclasses `SimBrancher`, so `generate`, `ground_truth`, `run_policy` and `evaluate` are the PushT code paths. Only the env primitives differ:

- **Envs.** Each pooled env is a lerobot `LiberoEnv` (`lerobot.sim.integrations.libero`, `obs_type="pixels_agent_pos"`). A reset is therefore exactly lerobot-eval's: hard reset, the seed's init state, 10 no-op settle steps, then the control mode. The brancher steps that env, which in 0.7.1 never resets itself on termination.
- **Episodes.** Episode `i = seed - seed_base` runs task `task_ids[i % n_tasks]` from init state `(init_state_offset + i // n_tasks) % 50`. The harness uses `seed_base 9400` and offset 25. Closed-loop tuning uses offset 25 and the final evaluation offset 0. The final scenes (init states 0 to 24) are thus in no harness anchor and no value-head training row.
- **Snapshots.** `snapshot(seed, prefix)` replays reset plus prefix (deterministic, checked against the state recorded in the baseline episode) and captures a `LiberoSnapshot` (controller goal, gripper action, counters, warm start) in `Snapshot.extra`. Branches restore that in any pooled env of the task. A snapshot without it falls back to the checked replay.
- **Observations.** `{"pixels", "image2", "agent_pos", "task"}`, built like lerobot's `canonical_observation`: images rotated by 180 degrees, state = eef position + eef axis-angle + gripper qpos. `pixels` is the world model's frame, the stored real frames, and pi0.5's `observation.images.image`.
- **Dense truth.** `G_short` and `real_dense` are the fraction of BDDL goal predicates satisfied (`LiberoBrancher.predicate_fraction`). As `review/LIBERO_PREREQS.md` notes, this is coarse: on LIBERO-10 it is 0, 0.5 or 1.
- **Candidates.** 16 per anchor as on PushT: 1 default, 7 pi0.5 samples, 6 knot perturbations, plus 2 bad chunks for delta actions. `hold` has zero arm deltas, and `reverse` negates them; both keep the gripper command. The trust region and the clamps are in LIBERO's action units: `--max_delta 0.06` and [-1, 1].
- **Splits.** Anchors are split 70 / 15 / 15 by seed within each task, so every task has test anchors.
- **pi0.5.** `LerobotVLABatchPolicy` builds lerobot-eval's batch (two images in [0, 1], the 8-D state, the instruction) and runs the saved preprocessor, then `predict_action_chunk(batch, noise=...)`, then the postprocessor. The flow-matching noise comes from the adapter's own generator, so policy samples are reproducible and do not consume the global RNG. `n_obs_steps = 1` and `chunk_start = 0`. `n_action_steps` (default 10) is the replanning period, independent of the checkpoint's 50. With the v2 layout, the scored dream frame is index 3 (t + 12).

The output layout is PushT's: per-anchor `.npz` latents, the `split` column, the instruction in `task`, `meta.json` with `reward_frame_indices`, and `provenance.json`. `reward/train_value_head.py --config-name libero_head` reads it as written (tested).

## 3. Video features

`Predictor.dream()` on a video-conditioned checkpoint needs the V-JEPA features of the real history frames (`review/LIBERO_PREREQS.md`, section 1). There are two call sites:
- `Dreamer.set_video_history(history_images)` computes them once per decision. Every dream of that decision reuses them: candidates, gradient steps and fresh-noise draws. It is a no-op for VAE-only checkpoints, so the PushT behaviour is unchanged.
- The harness computes them in `WorldModel.condition(frames)`, from the same FrameBuffer replay as the history latents. The gradient gate recomputes them from the anchor's stored `history_frames`.

## 4. Smaller fixes

- **Init state in `generate_episode.py`.** It was not fixed before. Every call built a fresh `n_envs=1` env, so every episode started from init state 0. It now sets `init_state_id` before the first reset: `--init_state_id`, or by default `seed % n_init_states`. Seed 0 still gives init state 0, so the upgrade-gate smoke run is unchanged.
- **Rename.** `construct_perturbed_lerobot_dataset.py` already used `LiberoEnvConfig`, through a try/except fallback to the 0.4.x name. The fallback is gone, since lerobot is pinned to 0.7.1, and `tests/test_lerobot_api.py` now treats any `LiberoEnv` import as an error.
- **`libero_head.yaml`.** `frame_indices: null` contradicted the harness's recorded frame and stopped training. It is now `auto`.
- **Gradient gate.** It did not put the instruction into the reward context, so a task-conditioned head raised an error. Found in the CPU run.

## 5. Verification

### On CPU, here

- **Test suite.** The full suite passes. The new tests cover:
  - the LIBERO harness table on stub LIBERO envs, with a stub VLA behind the real adapter and a tiny predictor with and without video conditioning;
  - training with the real `libero_head.yaml` on that output, then the gates with the trained head;
  - the closed-loop conditions, and `null_refine` equal to `baseline` down to the final state hash;
  - the init-state fix and the rename.
- **Real LIBERO.** These ran on lerobot 0.7.1's `LiberoEnv` with LIBERO from source, robosuite 1.4.0 and MuJoCo 3.3.3, at 128 px renders. The policy was a stub VLA (random actions through `LerobotVLABatchPolicy`) and the world model a tiny random checkpoint saved to disk. Every step went through the CLIs:
  - `generate --env libero` on 2 tasks, 4 episodes and 4 anchors, about 13 s per anchor. Every replayed anchor matched the state recorded during its baseline episode, across different env instances.
  - `python -m reward.train_value_head --config-name libero_head` on the output (task-ID text input).
  - `evaluate --reward value_head --gradient_refine`.
  - `libero_closed_loop.py` with `baseline`, `null_refine`, `refine` and `oracle_best_of_n` on 2 episodes each. `null_refine` ended in the same MuJoCo state as `baseline` (4 triggered decisions per episode).
  - `analyze_closed_loop.py` on those results.
- **Scripts.** Every SLURM script passes `bash -n` and shellcheck at warning level. `common_libero.sh` was sourced locally and wrote a valid LIBERO config.

### Not checked (needs a GPU or the real assets)

- **pi0.5 itself.** Its weights were not downloaded. The adapter was only exercised with a stub that has pi0.5's `predict_action_chunk(batch, noise=)` signature. Not checked: the real preprocessor, the tokenizer on the `task` list, the bf16 model and the baseline success rate at `n_action_steps=10`.
- **The real world model.** Untested: training `configs/libero_v2.yaml`, its step rate and memory, V-JEPA 2 features through `encode_video_history`, and SD-VAE latents in the harness. Only a stub video encoder was used.
- **The data convention** of `lerobot/libero_plus`, the 180-degree image rotation and the 8-D state (README section 9). The state dimension is guarded at load; the image orientation is not.
- **GPU behaviour:** EGL rendering, bf16 autocast in the dreams, and GPU nondeterminism (`28_*` reports it).
- **Robometer gate T1** on LIBERO harness output. The script reads the same columns and arrays as on PushT, but Robometer was not run.
- **The failure-dataset regeneration (`21_*`)**, including xVLA and `LeRobotDataset.create`. Only the init-state logic is tested.
- **Every time and GPU-hour figure** in `slurm/a100/README.md`. All are estimates.

## 6. Open points

- `analyze_closed_loop.py` pools LIBERO episodes over tasks. The plan's task-stratified statistics are not implemented. `results.json` carries `success_rate_per_task` and per-episode `task_id`.
- `G_short` is coarse on LIBERO. A shaped object-to-region distance (REWARD_IMPL_PLAN, the alternative to the predicate fraction) is not implemented.
- `lambda_teach` in `libero_head.yaml` has no effect on harness rows: they carry no `teacher_progress`. Teacher labels reach the head only once latents are encoded for the teacher-labelled datasets.
- The harness stores frames at the render size (256 px). At 16 to 40 candidates x 5 offsets per anchor, that is about 15 to 40 MB per anchor and roughly 2 GB for 100 anchors.
