# Fix log for review/FIX_PLAN.md

All changes are in the working tree of this worktree; nothing is committed.
Section numbers (1.1, 2.2, ...) refer to `review/REPO_REVIEW.md`, item numbers
(1 to 23) to `review/FIX_PLAN.md`. No GPU runs, training or weight downloads
were done. lerobot is not checked out here; the lerobot v0.4.3 API used
(`make_pre_post_processors(..., pretrained_path=...)`) and the gym-pusht state
API were read on GitHub.

Every review issue the plan addresses was re-checked against the code before it
was fixed. All of them are real as described. One fix in the plan (item 23,
`find_unused_parameters`) turned out to be unsafe and was not applied; see below.

## Per-item status

### Phase 1: shared infrastructure

| # | Item | Status |
|---|------|--------|
| 1 | One checkpoint loader (3.1, 1.8, 1.9) | Done. `models/checkpoint.py:load_predictor(path, device, use_ema=None, fallback_config=None)`. Rebuilds `PredictorConfig` from every saved field (unknown deprecated keys such as `use_scalar_tokenizer` are dropped with a warning; missing new keys keep the legacy defaults), strips `_orig_mod.`, applies `ema_shadow` (default: EMA when present), and enforces one key policy: unexpected keys raise, missing keys raise unless they are frozen parameters or buffers of frozen top-level modules, which is exactly what `Trainer.save_checkpoint` omits (covers `_image_encoder.vae.`, `_video_encoder.`, and the SmolVLA / XVLA / PI05 towers; listed in `FROZEN_PREFIXES`). The model carries `checkpoint_info` (path, step, weights used, state-dict SHA-256, stored norm stats and data split). Replaced the loaders in `closed_loop_eval.py`, `evaluate.py`, `full_eval.py` and `predictor_inference.py`; `closed_loop_gates.py`, `recalibrate_reward_env.py`, `env_video_comparison.py`, `evaluate_mean.py`, `libero_video_comparison.py`, `metaworld_video_comparison.py` and `diag_action_conditioning.py` reach it through those. |
| 2 | Provenance helper (3.4) | Done. `models/provenance.py:provenance()` records git SHA and dirty flag, lerobot version (and SHA when `./lerobot` is a git checkout), checkpoint path, step, weights and state-dict SHA-256, an embeddings-dir hash, and the args. Written into `results.json` (closed loop and `full_eval.py`), `calibration.json`, `analysis.json` (with each input run's provenance and args hash) and `evaluate_mean.py`'s JSON. `reward/evaluate_reward.py` also writes a calibration file; it was left alone (reward side, out of scope). |
| 3 | Device-aware autocast (1.15) | Done. `Dreamer` uses `torch.autocast(device.type, ...)` (`autocast_dtype=None` disables it); the gates use `device.type` too and no longer call CUDA-only memory APIs on CPU. All `torch.device("cuda")` hardcodes in the gates and recalibration became `--device`. |
| 4 | Thin reward interface | Done. `scripts/refinement.py:RewardModel` Protocol (`score(latents)`, `encode_current(frame)`) and `LatentRewardAdapter`, which wraps `LatentReward` without touching it (`score` = `calibrated`). `Dreamer` wraps any object with `calibrated` automatically. `reward/latent_reward.py` and `reward/goal_embedding.py` are unchanged. |

### Phase 2: refinement correctness

| # | Item | Status |
|---|------|--------|
| 5 | Execution-window alignment (1.2) | Done. `KnotLayout` / `layout_from_config()` derive knots from the checkpoint config (`action_offsets`, `future_offsets`, `horizon`, `horizon_skip`) and assert `num_knots == horizon // horizon_skip`; `--num_knots` / `--horizon_skip` are now only checked against it. `--optimize_window {executed,all}` (default `executed`): knots with offset < `n_action_steps` (chunk indices 1, 4, 7) are optimized, the others are frozen at the policy's values. A knot just past the window (offset 9) touches only the last executed action with weight 1/3; it is frozen so the executed change is fully attributable. `--reward_frame {end_of_executed,last,mean_executed}` (default `end_of_executed`: first dreamed frame at or after t + 8, i.e. t+9). Every decision logs `exec_delta_norm` and `nonexec_delta_norm` (env units) and the knot deltas. |
| 6 | Step rule (1.3) | Done. `--optimizer {sgd_normalized,adam}` (default `sgd_normalized`): step `lr * g / ||g||` over the optimized knots, projection onto the trust region, all iterates plus the start point scored in one batched forward with the optimization noise, best kept (iterate 0 = the policy's knots, which then is not accepted). Gradient norms, best iterate and `knot_delta_absmax` are logged. `adam` is the legacy last-iterate rule. |
| 7 | Fresh-noise acceptance (1.4) | Done. `--accept_noise_draws` (default 4) paired fresh draws for the original and the chosen candidate in one batch; accept if the mean gain exceeds `--accept_margin` and `--accept_se_mult` (default 2.0) standard errors. `r_after` is the fresh-noise value; `r_after_insample` and `r_before_fresh` are logged separately and aggregated. `0` restores in-sample acceptance. |
| 8 | Trigger in the dream domain (1.5) | Done. `--r_now_source {dream0,real}` (default `dream0`, the reward of dream frame 0 from the same dream as r0). The RMS and cosine latent gap between dream frame 0 and the real current frame are logged per decision; `--max_dream_gap` vetoes refinement. With the v2 layout dream frame 0 is t+3, so the gap is then a drift measure rather than a same-time error (documented in the code). |
| 9 | Controls (2.2) | Done, all sharing the trigger and cooldown: `null_refine`, `random_perturb` (random signs at the trust-region size on the optimized knots, or magnitudes drawn from `--random_delta_file`, a JSON list or a refine output dir; accepted with `--random_accept_prob`), `resample`, `policy_best_of_n`, `oracle_best_of_n`. gym-pusht only exposes `_set_state` (via `reset(options={"reset_to_state": ...})`), which sets positions and steps the space once without restoring velocities, so the oracle uses replay: `EnvReplayer` replays `reset(seed)` plus the executed prefix in a non-rendering `obs_type="state"` env and asserts the replayed physical state (agent pos/vel, block pos/vel/angle/angular vel) equals the live one. `--log_realized` logs realized versus predicted gain for accepted proposals with the same mechanism; `aggregate()` reports their means and correlation. Policy resamples use a separate generator so the main policy stream stays paired with the baseline. |
| 10 | Small closed-loop bugs (1.15, 2.3, 2.4) | Done. Resume: each episode stores `args_hash` (non-semantic args excluded); a mismatch, or a pre-review episode file without a hash, stops the run unless `--force_resume`. `analyze_closed_loop.py`: runs keyed by `--label` (stored in results.json) or the directory name, `LABEL=path` accepted, duplicates are an error; `--primary A B` declares the primary comparison and Holm is applied over all secondary McNemar and Wilcoxon p-values; reports episodes with at least one acceptance and success conditional on it (read from the episode files for older results). Viz markers use `RefineStats.env_step`. History offsets come from the checkpoint config. Seed convention (tune on 5000-5199, final once on 1000-1299) is in the README and the `closed_loop_eval.py` docstring. |
| 11 | Gate 4 (1.11) | Done. Compares dream frame j with `frames[t + future_offsets[j]]`, uses the recorded `agent_pos[t]` as state, runs `--anchors_per_episode` anchors over `--episodes` seeds with the closed-loop configuration, and reports latent cosine, latent MSE and reward error per horizon step. Default checkpoint and embeddings in `closed_loop_gates.py` and `recalibrate_reward_env.py` now point at `predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt` and `embeddings/pusht_env_384_32` (3.5). |
| 12 | Calibration race (1.15) | Done. `recalibrate_reward_env.py` never writes a stub into the output dir (the identity calibration needed to construct `LatentReward` lives in a private temp dir), writes every file with temp file + `os.replace`, writes `calibration.json` last and stores provenance and holdout metrics in it. `closed_loop_eval.py` compares that provenance's state-dict hash with the loaded model and refuses a mismatch (`--allow_calibration_mismatch` to override). New `slurm/recalibrate_reward_768.sh` and `slurm/submit_closed_loop_768.sh` (recalibration job, then every condition with `--dependency=afterok`); `slurm/closed_loop_eval_768.sh` no longer recalibrates and requires a pinned `CKPT_STEP` instead of `checkpoint_latest.pt`. |
| 13 | Policy processors (1.14) | Done. `load_policy` first loads the processors saved with the policy (`make_pre_post_processors(policy.config, pretrained_path=policy_id, preprocessor_overrides=...)`), falls back to the old reconstruction with the ImageNet override only on failure, with a warning, and records `processors=pretrained|reconstructed` in the provenance. Gate 6 (`--gate baseline_rate --results <baseline results.json> --reference_success <model card value>`) checks the baseline against the reference with an exact binomial 95% CI. Whether the hub repo ships processor files could not be checked offline; the first run prints which path was taken. |

### Phase 3: model and data fixes (flagged, backward compatible)

| # | Item | Status |
|---|------|--------|
| 14 | Tokenizer (1.1) | Done. `PredictorConfig.dim_aware_tokens=False`; when true, `token_i = Linear2(GELU(Linear1(x_i) + E_i))` with the same parameters and state-dict keys, masked mean pool kept. Turned on in `configs/pusht_v2.yaml`, `configs/libero.yaml`, `configs/metaworld.yaml` and `configs/droid.yaml`. |
| 15 | Temporal alignment (1.6) | Done. `history_offsets` / `future_offsets` / `action_offsets` (None = legacy `range(-15,0,3)` / `range(0,15,3)` / `range(0,15,3)`); v2 uses (-12..0), (3..15), (0..12). Used by `data/loader.py` (`delta_timestamps`), `FrameBuffer`, the knot layout, gate 4 and `env_video_comparison.py`. `causal_action_conditioning=False`; when true the temporal blocks are conditioned per frame on the running mean of actions 0..k instead of the time-mean (per-token AdaLN modulation; the legacy path is unchanged). The spatial-block conditioning and the temporal action bias were already causal. Offsets and causal conditioning are set only in `pusht_v2.yaml`; the LIBERO / Meta-World / DROID configs only get `dim_aware_tokens`. |
| 16 | Shared normalization (1.7) | Done. Global or per-dataset `norm_override` (`{action, state}: {min, max}`); `pusht_v2.yaml` uses the [0, 512] box for both datasets. The stats actually used (per dataset, plus top-level action/state when all datasets agree) are saved in every checkpoint as `norm_stats`; `build_mapper` reads them and falls back to the `WM_DATASET` hub stats for old checkpoints. |
| 17 | Split and eval hygiene (2.8, 1.10, 1.12) | Done. Seeded episode split (`training.val_fraction`, `split_seed`) passed to `LeRobotDataset(episodes=...)` and stored in checkpoints as `data_split`. Validation flow loss with fixed noise (per-batch seeded generator) and fixed timesteps every `save_interval`, used for best-checkpoint selection; without a split, selection uses the mean training loss since the last save instead of the last mini-batch. The previous best is only deleted with `keep_best_only: true`. `augment` flag (training only); every eval path passes `augment=False`. `mask_padded_future` masks the flow loss on frames flagged by `<image_key>_is_pad`. torch, numpy, random, accelerate and the dataloader generator / workers are seeded (`training.seed`, default 0). `full_eval.py` (`--split val`, falls back to the tail with a warning for old checkpoints), `evaluate.py` and `evaluate_mean.py` (`--split val`) use the held-out episodes via `data/loader.py:eval_dataset_kwargs`. Resuming a run with a flipped behaviour flag (tokenizer, causal conditioning, offsets) now raises. |
| 18 | CNN latent stats (1.13) | Done. `cnn_stats_mode` (`freeze` legacy, `ema` in v2); the trainer logs the stats' norms and drift at every log step. |
| 19 | Retrain launcher | Done. `configs/pusht_v2.yaml`, `slurm/scripts/train/pusht_v2.sh`; README section "PushT v2" lists every change. |

### Phase 4: tests, dependencies, cleanup, performance

| # | Item | Status |
|---|------|--------|
| 20 | Tests (3.2) | Done. `tests/` (45 tests, CPU, tiny CNN-encoder `PredictorConfig`, no lerobot, no downloads): tokenizer permutation (legacy invariant, documented; dim-aware not), mapper round trip and equivalence with `Observation._normalize`, FrameBuffer offsets versus the loader for both layouts, latent ring buffer versus re-encoding, `dream(noise) == predict_future`, causal conditioning, loader strictness and old-format checkpoints, EMA rule, knot window and reward frames, trust region and best iterate, fresh-noise acceptance, every `refine()` condition, McNemar on a hand table, Holm, CLI resolution and args hash, and a bit-exact comparison of `--legacy_refinement` against a verbatim copy of the pre-review gradient and best-of-N code (including RNG consumption). `scripts/test_action_conditioning.py` renamed to `scripts/diag_action_conditioning.py` (references updated, including one line in `review/VLA_CLOSED_LOOP_PLAN.md`); `[tool.pytest.ini_options] testpaths = ["tests"]`. |
| 21 | Dependencies (3.3) | Done. Added scipy, gym-pusht, lpips, scikit-image and `imageio[ffmpeg]` (mp4 writing in `env_video_comparison.py`); pytest moved to a `dev` dependency group with ruff; hatch packages now `models, scripts, data, reward`; empty `[tool.uv] dev-dependencies` removed; `requirements.txt` deleted (out of sync, cannot be regenerated without the new lock). README documents lerobot 0.4.3 (`git -C lerobot checkout v0.4.3`); the source stays an editable path. `uv.lock` was not regenerated. |
| 22 | Cleanup (3.5) | Done. Dead top-level `checkpoint_dir` removed from `config.yaml`, `pusht.yaml`, `pusht_best.yaml`, `calvin.yaml`, `xarm.yaml`, `metaworld.yaml` (the comment in `pusht_best.sh` fixed); the commented-out copy at `data/loader.py:1-234` deleted; docs drift fixed (`configuration.md` horizon 15/3, EMA, new fields; `architecture.md` `context_fusion`; README encoder description and closed-loop section with the recalibration step); conda env name unified to `hal` (README, docs). |
| 23 | Performance (4) | Mostly done. Latent ring buffer in `FrameBuffer` (`--latent_cache`, default on), resize on the device (`preprocess_on_device`), `--no-grad_checkpointing` for the dream and `training.grad_checkpointing` for the DiT, optional `--compile_dream`. **Skipped: `find_unused_parameters` only with secondary views.** Not safe: the `_null_action` / `_null_state` parameters are unused in every step of a dataset that always has actions and state (all PushT data), and DDP with `find_unused_parameters=False` raises on that. It stays `True` (now a `training.find_unused_parameters` option). Batched multi-episode evaluation (`gym.vector`) was not attempted (not in the plan). |

## Files changed

Modified: `README.md`, `pyproject.toml`, `configs/{config,calvin,droid,libero,metaworld,pusht,pusht_best,xarm}.yaml`, `data/loader.py`, `data/utils.py`, `docs/{architecture,configuration,getting-started,usage}.md`, `models/{config,dit,encoder,predictor,tokenizer}.py`, `scripts/{analyze_closed_loop,closed_loop_eval,closed_loop_gates,env_video_comparison,evaluate,evaluate_mean,full_eval,metaworld_video_comparison,predictor_inference,recalibrate_reward_env,refinement,train}.py`, `slurm/closed_loop_eval.sh`, `slurm/closed_loop_eval_768.sh`, `slurm/scripts/train/{meta_novideo,pusht_best}.sh`, `review/VLA_CLOSED_LOOP_PLAN.md` (one renamed path).

New: `models/checkpoint.py`, `models/provenance.py`, `configs/pusht_v2.yaml`, `slurm/recalibrate_reward_768.sh`, `slurm/submit_closed_loop_768.sh`, `slurm/scripts/train/pusht_v2.sh`, `tests/` (conftest and 7 test modules), `scripts/diag_action_conditioning.py` (renamed).

Deleted: `requirements.txt`, `scripts/test_action_conditioning.py` (renamed).

Untouched: `reward/` (all files), `review/REWARD_MODEL_OPTIONS.md`, `uv.lock`.

## New flags and defaults

`PredictorConfig` (all defaults = legacy behaviour):

| Field | Default | v2 |
|---|---|---|
| `dim_aware_tokens` | `False` | `True` |
| `causal_action_conditioning` | `False` | `True` |
| `history_offsets` / `future_offsets` / `action_offsets` | `None` (legacy layout) | `[-12,-9,-6,-3,0]` / `[3,6,9,12,15]` / `[0,3,6,9,12]` |
| `cnn_stats_mode` | `"freeze"` | `"ema"` |

Hydra / `TrainingConfig`: top-level `norm_override` (also per dataset), `history_offsets`, `future_offsets`, `action_offsets`; `training.seed=0`, `val_fraction=0.0`, `split_seed=0`, `val_batches=20`, `keep_best_only=false`, `augment=true`, `mask_padded_future=false`, `find_unused_parameters=true`, `grad_checkpointing=true`.

`scripts/closed_loop_eval.py` (corrected default / value under `--legacy_refinement`):

| Flag | Default | Legacy |
|---|---|---|
| `--condition` | adds `null_refine`, `random_perturb`, `resample`, `policy_best_of_n`, `oracle_best_of_n` | |
| `--optimize_window` | `executed` | `all` |
| `--reward_frame` | `end_of_executed` | `last` |
| `--optimizer` | `sgd_normalized` | `adam` |
| `--accept_noise_draws` | `4` | `0` |
| `--accept_se_mult` | `2.0` | (unused) |
| `--r_now_source` | `dream0` | `real` |
| `--weights {auto,ema,raw}` | `auto` (EMA if present) | `raw` |
| `--latent_cache` | on | off (also CPU-side resize) |
| `--max_dream_gap` | none | none |
| `--random_accept_prob`, `--random_delta_file` | `0.5`, none | |
| `--log_realized`, `--force_resume`, `--allow_calibration_mismatch`, `--compile_dream` | off | |
| `--grad_checkpointing` | on | on |
| `--label` | output dir name | |
| `--horizon_skip`, `--num_knots` | `None` (read from checkpoint, checked if given) | |

Explicit flags win over `--legacy_refinement`. Other scripts: `closed_loop_gates.py` `--weights`, `--device`, `--anchors_per_episode`, `--results`, `--reference_success`, gate `baseline_rate`; `recalibrate_reward_env.py` `--weights`, `--device`; `analyze_closed_loop.py` `--primary`; `full_eval.py` `--split {val,tail}`, `--no_ema`; `evaluate.py` / `evaluate_mean.py` `--split {val,all}`; `predictor_inference.load_predictor(use_ema=None)`. SLURM env vars: `CKPT_STEP` (required for the 768 scripts), `EMBEDDINGS_DIR`, `WEIGHTS`, `SEED_BASE`, `OUT_ROOT`, `CKPT_ROOT`, `RESUME`.

## Behaviour changes for old checkpoints

The network computation is unchanged: every new `PredictorConfig` field defaults to the legacy behaviour, the legacy `modulate` / tokenizer paths are bit-identical (tested), and an old-format checkpoint loads to identical weights (tested). What changes, by intent:

1. **EMA weights by default (1.9).** `closed_loop_eval.py` (with `--weights auto`), the gates, recalibration, `full_eval.py` and `predictor_inference.py` now load EMA weights when the checkpoint has them; they used raw weights before (`evaluate.py` already used EMA). For the CNN models this also changes the encoder, so **existing reward calibrations (computed with raw weights) do not match EMA weights**. `closed_loop_eval.py` detects this (calibration without provenance + EMA weights) and stops with instructions; use `--weights raw` (the default in `slurm/closed_loop_eval.sh`) or recalibrate.
2. **`full_eval.py` builds the correct architecture (1.8).** It used to drop `use_video_conditioning` and other fields; checkpoints trained without video conditioning were evaluated with random cross-attention. Numbers from `full_eval.py` on such checkpoints change (they were wrong).
3. **Strict loading.** Checkpoints that previously loaded with silently missing trainable keys now raise.
4. **Evaluation data.** Eval paths no longer augment images; with a recorded split they use the held-out episodes. Old checkpoints have no split, so `full_eval.py` falls back to the old tail with a warning (that tail was trained on).
5. **Closed loop defaults.** Refinement now uses the corrected window, scored frame, step rule, fresh-noise acceptance and dream-domain trigger. `--legacy_refinement` reproduces the old loop exactly (tested bit for bit on CPU against the pre-review code, including RNG consumption).
6. **Resume.** Reusing an output dir whose episode files lack an args hash (all pre-review runs) stops unless `--force_resume`.
7. **Training of existing configs.** `training.seed` now defaults to 0 (runs become seeded); best-checkpoint selection uses the mean training loss since the last save and never deletes the previous best. Resuming an old LIBERO / Meta-World / DROID run with the updated config raises because `dim_aware_tokens` flipped; pass `model.dim_aware_tokens=false`. `pusht.yaml` and `pusht_best.yaml` keep the legacy model behaviour, so the running 768 job resumes unchanged.

## Test and lint results

Scratch venv (Python 3.11, CPU torch 2.15, torchvision, diffusers, transformers, accelerate, hydra-core, scipy, opencv-headless, datasets, wandb; no lerobot):

- `pytest`: **45 passed** (`tests/`, about 2 s).
- `ruff check .`: 190 findings, all pre-existing (196 at HEAD). No file has more findings than at HEAD (the renamed `diag_action_conditioning.py` keeps its 2); every new file is clean except one pre-existing false positive (`SIM300` on `D > self.max_dim` in `models/tokenizer.py`). The remaining findings are in untouched code, which the plan says not to reformat.
- `python -m py_compile` on all 30 touched or new Python files: OK.
- `closed_loop_eval.py`, `closed_loop_gates.py`, `recalibrate_reward_env.py`, `analyze_closed_loop.py`: `--help` parses without lerobot installed (lerobot and gym imports are now lazy; `data/loader.py` imports lerobot lazily too).
- Scratch smoke runs (not committed): `run_episode` for all 8 conditions plus `--legacy_refinement` against stubbed lerobot modules, a deterministic toy env and a fake policy (null_refine matched baseline; replay determinism assertion held; realized gains logged; visualizations and aggregates written); `Trainer` validate / save / load with the shared loader / resume guard on a fake loader (validation loss deterministic across calls; previous best kept; EMA, `norm_stats` and `data_split` round-tripped).

Not verified here (needs lerobot, gym-pusht, GPU or the cluster): the real policy and env path, the processor loading from the hub, the replay determinism with the real gym-pusht, LeRobotDataset with `episodes=` and `*_is_pad`, Hydra composition of `pusht_v2.yaml`, multi-GPU training.

## What to run next

```bash
# 0. Dependencies
git -C lerobot checkout v0.4.3
uv lock && uv sync          # new deps; uv.lock was not regenerated
uv run pytest && uv run ruff check
# conda on the cluster: pip install -e . pytest ruff   (env name: hal)

# 1. Policy sanity (1.14): baseline with the saved processors, then gate 6
python scripts/closed_loop_eval.py --condition baseline --seed_base 5000 --num_episodes 200 \
    --output_dir eval_output/closed_loop/tuning/baseline
python scripts/closed_loop_gates.py --gate baseline_rate \
    --results eval_output/closed_loop/tuning/baseline/results.json --reference_success <model card>

# 2. Recalibrate the reward for each checkpoint you evaluate (EMA weights by default)
python scripts/recalibrate_reward_env.py \
    --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \
    --output_dir embeddings/pusht_env_384_32_ema
#    768 on the cluster: CKPT_STEP=<step> bash slurm/submit_closed_loop_768.sh

# 3. Gates with the evaluated configuration
python scripts/closed_loop_gates.py --gate env_dream --episodes 10 --anchors_per_episode 20 \
    --embeddings_dir embeddings/pusht_env_384_32_ema
python scripts/closed_loop_gates.py --gate mapper

# 4. Tune on seeds 5000-5199 only, then freeze; null_refine must match baseline
python scripts/closed_loop_eval.py --condition null_refine --seed_base 5000 --num_episodes 200 \
    --embeddings_dir embeddings/pusht_env_384_32_ema --output_dir eval_output/closed_loop/tuning/null_refine

# 5. Final rerun of every condition once on seeds 1000-1299 (fresh output dirs)
for c in baseline refine best_of_n null_refine resample policy_best_of_n oracle_best_of_n; do
  python scripts/closed_loop_eval.py --condition $c --seed_base 1000 --num_episodes 300 \
      --embeddings_dir embeddings/pusht_env_384_32_ema --log_realized \
      --output_dir eval_output/closed_loop/final_384_32/$c
done
python scripts/closed_loop_eval.py --condition random_perturb --seed_base 1000 --num_episodes 300 \
    --embeddings_dir embeddings/pusht_env_384_32_ema \
    --random_accept_prob <refine accept_fraction> --random_delta_file eval_output/closed_loop/final_384_32/refine \
    --output_dir eval_output/closed_loop/final_384_32/random_perturb
python scripts/analyze_closed_loop.py eval_output/closed_loop/final_384_32/*/results.json \
    --primary baseline refine --output_dir eval_output/closed_loop/final_384_32/analysis

# 6. Retrain the PushT world model with every fix (then repeat steps 2 to 5 on it)
sbatch slurm/scripts/train/pusht_v2.sh                 # then RESUME=1 sbatch ... to continue

# 7. Open-loop metrics on held-out episodes (v2 checkpoints have a recorded split)
python scripts/full_eval.py --checkpoint <v2 ckpt> --repo_id n3puiol/pusht_synthetic_10k_lerobotv3 \
    --image_key observation.image
```

To reproduce an old run exactly, add `--legacy_refinement` (implies raw weights) with the old embeddings dir and a new output dir.

## Things to check by hand

- That `lerobot/diffusion_pusht` ships saved processor files under lerobot 0.4.3. If the log shows `processors=reconstructed`, the fallback is in use, as before.
- The replay assertion in `EnvReplayer` with the real gym-pusht (it fails loudly if the pixel env and the state env diverge).
- `LeRobotDataset(episodes=...)` indexing and the presence of `observation.image_is_pad` in v0.4.3 batches before the v2 training run (the first v2 job logs the split sizes).
- That `[0, 512]` is the right box for `observation.state` in both PushT datasets.
- `--accept_se_mult 2` with 4 draws is conservative; it is a tuning-seed hyperparameter like `--accept_margin`.
- `cnn_stats_mode: ema` in v2 keeps the latent target moving for the whole run; switch to `freeze` if the logged drift stays large late in training.
