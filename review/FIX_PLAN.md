# Fix plan for the issues in REPO_REVIEW.md

Section numbers (1.1, 2.2, ...) refer to `review/REPO_REVIEW.md`.

**Out of scope:** the reward estimator itself (`reward/latent_reward.py` and `reward/goal_embedding.py` internals). Replacing it is being researched separately (`review/REWARD_MODEL_OPTIONS.md`). This plan only puts a thin interface around the reward, so it can be swapped later. The VLA / LIBERO adapters in `review/VLA_CLOSED_LOOP_PLAN.md` are out of scope too.

## Ground rules

- **No GPU runs, no training, no downloads of model weights.** Nothing in this plan needs them. Code, configs and SLURM launchers are prepared so the user can retrain and rerun.
- **Old checkpoints must keep loading and behave exactly as before.** Every change that alters the model's computation (tokenizer, temporal alignment, causal conditioning) sits behind a `PredictorConfig` flag:
  - **Flag defaults:** the old behaviour, so existing checkpoints, whose saved config lacks the key, keep working.
  - **New configs:** the PushT configs for the next training run set the new behaviour.
  - **Prefer the new behaviour when in doubt:** if a fix is unclear, pick the option that is correct for new runs and compatible with old ones.
- **Closed-loop changes** (refinement window, acceptance, trigger) are also CLI flags. The default is the corrected behaviour, and a `--legacy_refinement` switch reproduces the old one, so the old runs stay explainable.
- **Prose rules** for docs and comments: no em dashes, no "we".
- **No commits.** Leave all changes in the working tree.

## Phase 1: shared infrastructure (do first; later phases build on it)

1. **One checkpoint loader** (3.1, 1.8, 1.9): `models/checkpoint.py` with `load_predictor(path, device, use_ema: bool | None)`.
   - Rebuild `PredictorConfig` from every saved field, and strip `_orig_mod.`.
   - Apply `ema_shadow` when requested. The default is EMA if it is present; record which weights were used.
   - Strict key policy: raise on unexpected keys, and on missing keys outside frozen pretrained submodules (`_image_encoder.vae.`, `_video_encoder.`, and any others found by reading `models/`).
   - Replace the four loaders: `closed_loop_eval.py`, `evaluate.py`, `full_eval.py`, `predictor_inference.py`, plus any others found by grep.
2. **Provenance helper** (3.4): `scripts/provenance.py` or `models/provenance.py`, recording git SHA, dirty flag, lerobot version/SHA if importable, checkpoint path and state-dict SHA-256, EMA flag and args. Write it into every results/aggregate/calibration JSON.
3. **Device-aware autocast** (1.15): use `device.type` instead of a hardcoded `"cuda"`.
4. **Thin reward interface** in `scripts/refinement.py`: a `Protocol` with `score(latents) -> Tensor` and `encode_current(frame)`. The current `LatentReward` satisfies it unchanged.

## Phase 2: refinement correctness (no retraining needed)

5. **Execution-window alignment** (1.2). Derive the knot layout from the checkpoint config (`horizon`, `horizon_skip`) instead of CLI args, and assert `num_knots == horizon // horizon_skip`.
   - Add `--optimize_window {executed,all}` (default `executed`). Only knots that affect executed actions are optimized; the others are frozen at the policy's values.
   - Add `--reward_frame {end_of_executed,last,mean_executed}` (default `end_of_executed`).
   - Log, per refinement, the norm of the executed deltas versus the non-executed ones.
6. **Step rule** (1.3). Add `--optimizer {sgd_normalized,adam}` (default `sgd_normalized`): a normalized gradient step, trust-region projection, and keeping the best iterate rather than the last.
   - Score all iterates in one batched forward at the end.
   - Log gradient norms and `|knots - knots0|`.
7. **Fresh-noise acceptance** (1.4). After refining or picking the best of N, re-score the original and the chosen candidate on M fresh noise draws (`--accept_noise_draws`, default 4, batched).
   - Accept if the mean difference exceeds `--accept_margin` and `--accept_se_mult` × its standard error.
   - `r_after` in the stats and in `aggregate()` reports the fresh-noise value; the in-sample value is kept separately as `r_after_insample`.
8. **Trigger in the dream domain** (1.5). Add `--r_now_source {dream0,real}` (default `dream0`), computed from the same dream.
   - Log the latent gap between dream frame 0 and the real current frame (L2 / cosine).
   - Add an optional veto, `--max_dream_gap`.
9. **Controls** (2.2), as new `--condition` values in `closed_loop_eval.py`, all sharing the trigger/cooldown logic:
   - `null_refine`: refine, but never accept. Must match baseline exactly.
   - `random_perturb`: matched magnitude: random-sign knot deltas at the trust-region size, or a size drawn from a logged delta distribution file if one is given, accepted with probability `--random_accept_prob`.
   - `resample`: on trigger, resample the policy with fresh noise.
   - `policy_best_of_n`: N policy samples, picked by dreamed reward.
   - `oracle_best_of_n`: same candidates, scored by true coverage after rolling out a cloned env.
     - Reach the clone by replaying `reset(seed)` plus the executed action prefix.
     - First check whether gym-pusht exposes a state get/set and use it if it does.
     - Verify determinism with an assertion on the replayed state.
   - For accepted refinements, also log realized versus predicted improvement (2.1 item 2), using the same clone-and-replay mechanism behind `--log_realized`.
10. **Small closed-loop bugs** (1.15):
    - Resume: store an args hash per episode, and refuse mismatches unless `--force_resume`.
    - `analyze_closed_loop.py`: key runs by directory or `--label`, not by condition. Apply Holm correction across secondary comparisons with one declared `--primary` pair. Report the number of episodes with at least one acceptance, and success conditional on that (2.4).
    - Viz markers: use the env step stored in `RefineStats`.
    - Read `HISTORY_OFFSETS` from the checkpoint config.
    - Seed ranges: add `--seed_base` documentation and a tuning-versus-final seed convention in the README (2.3).
11. **Gate 4** (1.11): compare against `frames[t + skip*j]`, use the recorded `agent_pos` as state, and average over many anchors and seeds. Update the stale default checkpoint and embedding paths in `closed_loop_gates.py` and `recalibrate_reward_env.py` (3.5).
12. **Calibration race** (1.15): atomic write (temp file + `os.replace`), no stub file, and provenance stored in `calibration.json`. In `slurm/closed_loop_eval_768.sh`, run recalibration as a separate job that the eval jobs depend on (`--dependency=afterok`), and pin a checkpoint step instead of `checkpoint_latest.pt`.
13. **Policy processors** (1.14): try loading the saved processors from the policy repo first. Fall back to the current reconstruction with a warning, and keep the ImageNet override only when the fallback is used. Add a gate that checks the baseline success rate against a reference value with a binomial CI.

## Phase 3: model and data fixes for the next training run (flagged, backward compatible)

14. **Tokenizer** (1.1): `PredictorConfig.dim_aware_tokens: bool = False`. When true, the dimension embedding enters before the nonlinearity (`MLP(concat(x_i, E_i))`, or `MLP(x_i * w + E_i)`), keeping the masked mean pool.
    - Turn it on in the PushT, LIBERO, Meta-World and DROID configs meant for the next run.
15. **Temporal alignment** (1.6):
    - Config fields for history offsets (the new default for new configs: `(-12, -9, -6, -3, 0)`) and future offsets `(3, ..., 15)`, with actions at `(0, ..., 12)`. Use them in `data/loader.py` `delta_timestamps`, in `FrameBuffer`, and in the closed loop.
    - `causal_action_conditioning: bool = False` in the DiT: when true, frame k is conditioned only on actions up to the one that precedes it, instead of on `actions_seq.mean(dim=1)`.
    - Make sure the knot/frame mapping in Phase 2 item 5 reads these offsets.
16. **Shared normalization** (1.7): allow a per-dataset or global `norm_override`, so every PushT dataset uses the env box [0, 512]. Save the normalization stats actually used inside the checkpoint, and have `build_mapper` read them from the checkpoint, falling back to the current `WM_DATASET` stats for old checkpoints.
17. **Train/val split and eval hygiene** (2.8, 1.10, 1.12):
    - Split by episode with `val_fraction` (seeded) and pass the episode lists to `LeRobotDataset(episodes=...)`.
    - Validation loss uses fixed noise and fixed flow-matching timesteps, computed every `save_interval`. Select the best checkpoint on it, and never delete the previous best unless `keep_best_only`.
    - `augment: bool`, off for every eval path.
    - Mask the loss on padded future frames, or drop those samples, using the `*_is_pad` flags (`data/utils.py`).
    - Seed torch, numpy, random and the dataloader generator.
    - `full_eval.py` and `evaluate*.py` use the val episodes.
18. **CNN latent stats** (1.13): config option to keep updating the stats (EMA) instead of freezing them at 2,000 steps; log their drift. Low priority.
19. **Retrain launcher:** a new `configs/pusht_v2.yaml` and `slurm/scripts/train/pusht_v2.sh` with every new flag on. Document in the README what changed.

## Phase 4: tests, dependencies, cleanup, performance

20. **Tests** in `tests/`, CPU-only with a tiny `PredictorConfig` and no lerobot import where possible (3.2):
    - the tokenizer with `dim_aware_tokens` is not permutation invariant (and the old one is, documented);
    - `ActionSpaceMapper` round-trips;
    - `FrameBuffer` offsets match the loader's `delta_timestamps`;
    - `dream(noise)` equals `predict_future` with the same noise;
    - the loader raises on bad keys and accepts old-format checkpoints;
    - the knot window selection;
    - the trust region and best-iterate behaviour of the new step rule;
    - fresh-noise acceptance;
    - `mcnemar_exact` on a hand-computed table, and the Holm correction.

    Also:
    - Rename `scripts/test_action_conditioning.py` to `scripts/diag_action_conditioning.py`, and update any references.
    - Add `[tool.pytest.ini_options] testpaths = ["tests"]`.
21. **Dependencies** (3.3):
    - Add scipy, gym-pusht, lpips, scikit-image and imageio to `pyproject.toml`.
    - Move pytest to a dev group.
    - Fix the hatch packages list (add `data`, `reward`).
    - Delete `requirements.txt`, or regenerate it from the lock.
    - Document the lerobot version and commit to use; `uv.lock` pins 0.4.3. Do not switch the source to git, just document it.
    - Do not regenerate `uv.lock`; note that the user must run `uv lock`.
22. **Cleanup** (3.5):
    - Delete the dead top-level `checkpoint_dir` keys and the commented-out copy in `data/loader.py:1-234`.
    - Fix the docs drift (`docs/configuration.md`, `docs/architecture.md`, and the README closed-loop section, including the recalibration step).
    - Use one conda env name.
23. **Performance** (4):
    - Keep a ring buffer of latents in `FrameBuffer`, so each frame is encoded once.
    - Do the GPU-side resize in `FrameBuffer.preprocess`.
    - Disable gradient checkpointing at small batch sizes (flag).
    - Keep `find_unused_parameters` only when secondary views are used.
    - `torch.compile` is optional, behind a flag.

## Done means

- Every item is implemented or explicitly marked skipped with a reason in `review/FIX_LOG.md`.
- The log lists:
  - the files changed;
  - new flags and their defaults;
  - which behaviour changes for old checkpoints (should be none, unless a bug fix like 1.8 intends it);
  - what the user must run: `uv lock`, the retrain, recalibration, the closed-loop reruns.
- `uv run ruff check` and the new tests pass in a scratch environment, or the log says why they could not be run.
- The PushT closed-loop entry point still parses its args and imports cleanly; this is verified at least by `python -m py_compile` on every touched file.
