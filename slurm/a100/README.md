# Running the reward pipeline on an A100 cluster

These scripts run the hybrid-reward work on A100 GPUs, either on a SLURM cluster or on a single server without SLURM (see "Running on one server" below). They cover:
- the upgrade gate for the lerobot 0.7.1 stack;
- training the PushT v2 world model;
- the PushT branching harness;
- the value-head size sweep;
- the closed loop with the value head;
- the first Robometer steps on LIBERO.

The background is in `review/REWARD_IMPL_PLAN.md`, and each part has its own notes:
- `review/BRANCHING_HARNESS.md`
- `review/VALUE_HEAD.md`
- `review/ROBOMETER_JUDGE.md`
- `review/LEROBOT_UPGRADE.md`
- `review/LIBERO_PREREQS.md`

All times and sizes below are estimates until the first runs report real numbers.

## What runs now, and what does not yet

| Step | Status |
|---|---|
| Environment, tests, upgrade gate | ready |
| PushT v2 world model training | ready |
| PushT branching harness, baseline gate table | ready |
| Value-head training and size sweep | ready |
| PushT closed loop with the value head | ready (thresholds need the tuning phase, see step 7) |
| Robometer gate T0, teacher labels (LIBERO) | ready |
| Robometer gate T1, LIBERO value head, LIBERO closed loop | **not yet** |

The steps marked "not yet" need a LIBERO world model (the old checkpoint is gone, so it has to be retrained) and four small pieces of integration work:
- the LIBERO brancher wired into `scripts/branching_validation.py`;
- `video_features` passed from the closed-loop `Dreamer`;
- the init-state fix in `data/libero/vla/generate_episode.py`;
- the `LiberoEnv` to `LiberoEnvConfig` rename in `data/libero/vla/construct_perturbed_lerobot_dataset.py`.

## Running on one server (no SLURM)

`run_local.sh` runs the same stage scripts on one machine and spreads them over its GPUs, one job per GPU (`PER_GPU=2` doubles that). A job starts as soon as its inputs exist:
- the upgrade gate runs on spare GPUs while the world model trains;
- the 4 branch shards, 14 sweep tasks and 7 closed-loop conditions run four at a time on 4 GPUs;
- the closed loop starts only if the upgrade gate passed.

Every job writes `logs/local/<tag>/<job>.log` and an exit code next to it. The sections below explain what each stage does and what to check; only the commands differ.

**Setup.** Clone the repo, check out the branch and install uv as in step 0 below (the `SBATCH_*` settings don't apply). Then:

```bash
bash slurm/a100/run_local.sh setup
```

**Smoke run** (well under an hour). Its numbers mean nothing; it only checks that every stage starts, uses the GPU and writes its outputs. Delete the `*_smoke` directories afterwards.

```bash
SMOKE=1 bash slurm/a100/run_local.sh pusht
```

**Full PushT pipeline** (upgrade gate, world model, harness, baseline, sweep, head selection, closed-loop tuning round). It takes a day or more, so run it inside tmux, or with `nohup ... &`:

```bash
tmux new -s pusht
```

```bash
bash slurm/a100/run_local.sh pusht
```

Rough wall clock on 4 A100s, not measured yet:
- world model 6 to 15 hours (one GPU; the upgrade gate runs next to it);
- harness about 1 hour;
- sweep 2 to 4 hours;
- closed-loop tuning 4 to 12 hours.

Running the same command again resumes: finished jobs are skipped (`FORCE=1` reruns them). Other settings:
- `GPUS="0 1 2"` to leave a GPU free;
- `SKIP_GATE=1` if the gate already passed;
- `DRY_RUN=1` to print the schedule without running anything.

**After it finishes,** check two things:
- the head against the baseline: `reports/value_head_selected.md` against `reports/global_latent.md` (step 6);
- the tuning round: `eval_output/closed_loop/value_head_pusht_v2_384/tune/analysis/`.

Each further tuning round needs its own output directory, because a closed-loop run refuses to resume with changed arguments:

```bash
CLOSED=eval_output/closed_loop/tune_theta07 CL_ARGS="--theta 0.7 --accept_margin 0.02" bash slurm/a100/run_local.sh closed
```

The final evaluation, once, with the frozen values:

```bash
PHASE=final CL_ARGS="<the frozen values>" bash slurm/a100/run_local.sh closed
```

**Single stages:** pass their names to run them in that order: `setup gate wm harness baseline sweep select closed analyze robometer_t0 teacher_labels`. Robometer gate T0 needs no world model. To run it during the PushT pipeline, give each runner its own GPUs:
- `GPUS="0 1 2"` for the PushT runner;
- `GPUS=3 bash slurm/a100/run_local.sh robometer_t0` in a second terminal.

## 0. One-time setup

On a login node:

```bash
git clone git@github.com:n3puiol/vla-world-models.git hal && cd hal
```

```bash
git checkout feat/diffusion-policy-vla-review
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Nothing needs copying: the training data, policies and reward models all come from the Hugging Face Hub, and the pipeline trains its own world model (step 2).

Set the cluster-specific SBATCH options once per shell, in your `~/.bashrc` or before submitting. sbatch reads these variables itself:

```bash
export SBATCH_PARTITION=<gpu partition> SBATCH_ACCOUNT=<account>
```

The scripts request a GPU with `#SBATCH --gres=gpu:a100:1`. If your cluster names A100s differently (for example `--gpus=a100:1` or a constraint), pass it on the command line, which overrides the script header. For the chained submit script, put it in `SB_OPTS`:

```bash
export SB_OPTS="--gres=gpu:a100_80g:1"
```

Then sync the environment and run the tests on a GPU node:

```bash
sbatch slurm/a100/00_setup.sh
```

Pass:
- the log prints `torch 2.10.0 cuda True 12.8 | lerobot 0.7.1 | transformers 5.22.2`;
- all tests pass.

If CUDA is not available, the node's NVIDIA driver is too old for the CUDA 12.8 wheels; ask for a newer driver or a different node type.

Every script reads its paths from `slurm/a100/common.sh`. Override any of them per job, e.g. `WEIGHTS=raw sbatch ...`:
- `CKPT`: the world model; by default the checkpoint with the best validation loss in `checkpoints/predictor_pusht_v2_384/` (named in its `best.json`);
- `WEIGHTS`: `ema` by default;
- `EMB`, `HARNESS`, `HEADS`, `CLOSED`: output directories, all named after `TAG` (`pusht_v2_384`).

Every stage must use the same `CKPT` and `WEIGHTS`. A value head or a reward calibration refuses to load against other weights.

## 1. Upgrade gate (do this before trusting any new number)

This checks that the lerobot 0.4.3 to 0.7.1 and torch 2.7 to 2.10 upgrade did not move the diffusion-policy baseline.

```bash
sbatch slurm/a100/01a_upgrade_gate_pre.sh
```

```bash
sbatch slurm/a100/01b_upgrade_gate_post.sh
```

`01a` builds a separate worktree at the last pre-upgrade commit (`e829f44`) with its own lerobot 0.4.3 environment. Skip it if `eval_output/upgrade_gate/pre_upgrade/results.json` already exists. `01b` also runs one pi0.5 LIBERO-10 episode as a smoke test; that downloads about 7.5 GB once. When both finish:

```bash
sbatch slurm/a100/01c_upgrade_gate_compare.sh
```

Pass:
- the post-upgrade success rate lies inside the exact binomial 95% CI of the pre-upgrade run;
- the `01b` log says `processors=pretrained`;
- the pi0.5 episode runs to the end.

If it fails, check the policy processors first, then the diffusers scheduler (`review/LEROBOT_UPGRADE.md`, section 6). Don't run the later steps until this passes.

About 1 to 2 GPU-hours each for `01a` and `01b`.

## 1b. Smoke run (about 20 to 40 minutes, before the full pipeline)

```bash
SMOKE=1 bash slurm/a100/submit_pushT_pipeline.sh
```

This runs the whole PushT chain at a tiny size into separate `*_smoke` directories:
- a 200-step world model;
- 6 episodes and 6 anchors in one shard;
- 2 sweep configurations with 2-member ensembles;
- 3 closed-loop conditions, 3 episodes each.

Its numbers mean nothing. It only checks that every job starts, finds its inputs, uses the GPU, and writes its outputs. Fix whatever fails, delete the `*_smoke` directories, then run the full pipeline. It can run while the upgrade gate (step 1) is still going.

## 2-7. PushT pipeline in one go

Once the gate passes, one command submits everything below as a dependency chain:

```bash
bash slurm/a100/submit_pushT_pipeline.sh
```

It prints the job ids. Each step can also be submitted on its own, as described below. That is useful for reruns. If the world model is already trained, the submit script skips step 2 (set `RETRAIN_WM=1` to train it again).

### 2. Train the v2 world model

```bash
sbatch slurm/a100/00b_train_world_model.sh
```

This trains the 384-wide, 8-layer PushT model with every review fix on (`configs/pusht_v2.yaml`):
- dimension-aware action tokens;
- a history that ends at the current frame;
- causal action conditioning;
- one [0, 512] action normalization stored in the checkpoint;
- an episode-level validation split.

It runs 100k steps at batch size 32 on `n3puiol/pusht_synthetic_10k_lerobotv3` and `lerobot/pusht`. Checkpoints go to `checkpoints/predictor_pusht_v2_384/`, and `best.json` there names the one with the lowest validation loss. Every later step uses that one.

If the job hits its time limit, submit it again: it resumes from `checkpoint_latest.pt`. Set `WANDB_ENABLED=true` to log to Weights & Biases. Extra Hydra overrides go in `WM_OVERRIDES`.

Estimate: roughly 6 to 15 GPU-hours (not measured yet on an A100). Check the first log lines for the step rate and the validation loss.

### 3. Branching harness (training data and measuring set)

```bash
sbatch slurm/a100/02a_harness_rollouts.sh
```

```bash
sbatch --dependency=afterok:<rollouts job id> slurm/a100/02b_harness_branch.sh
```

`02a` runs 80 baseline episodes and picks 200 anchors. `02b` branches them in 4 array shards: at each anchor it runs 16 candidates in the simulator, continues each one with the policy, and dreams 4 noise draws. It is resumable: resubmit to continue.

Output: `eval_output/branching/pusht_v2_384/`, with `candidates.parquet`, `meta.json` and `provenance.json`. The value-head trainer reads this directory as it is: the latents, the harness's own train/val/test split (so the test anchors never reach training), the scored dream frame and the world-model provenance. If `candidates.parquet` is missing after every shard finished, resubmit one task: `sbatch --array=0 slurm/a100/02b_harness_branch.sh`.

About 3 GPU-hours in total, under 1 hour of wall clock over 4 GPUs.

### 4. Baseline gate table (the number to beat)

```bash
sbatch slurm/a100/02c_reward_calibration.sh
```

```bash
sbatch slurm/a100/03_harness_eval_baseline.sh
```

`02c` calibrates the old reward (`GlobalLatentReward`) for the v2 encoder: goal and start embeddings from 50 baseline rollouts, then a fit to coverage. A `GATE FAILED` line in its log means the old reward tracks coverage poorly under this model. That is a result for the comparison, not an error.

`03` scores it on the test anchors through gates T0 to T4. The output is `eval_output/branching/pusht_v2_384/reports/global_latent.md`. Its most important lines:
- **T1:** the within-anchor Spearman with `G_out` on real futures;
- **T2:** the same on dreams;
- **T3:** the slope of real versus predicted gain.

### 5. Value-head size sweep

```bash
sbatch slurm/a100/04_head_sweep.sh
```

14 array tasks, each training a value-head ensemble on the harness data:
- `d_model` {32, 64, 128} x `n_layers` {1, 2} x `token_patch` {1, 2} (1 = 14x14 tokens, 2 = 7x7), each with 5 separate heads;
- two shared-trunk ensembles (one trunk, 5 output heads) at d_model 64 and 128.

Parameter counts per head run from about 20k to 485k; the default size is d_model 128 with 2 layers. Each head scores the same dream frame the closed loop scores (read from the harness's `meta.json`). Each task also scores its head on the validation anchors from the cached candidates.

About 0.5 to 1 GPU-hour per task.

Why the sweep: the harness gives about 2,200 training rows, so the default head (about 0.5M parameters per head, 2.4M for 5) is likely too large for the data. The sweep lets the validation data decide instead of guessing.

### 6. Select the head size and run its test gates

```bash
sbatch slurm/a100/05_head_select.sh
```

`scripts/summarize_head_sweep.py` ranks the runs by within-anchor Spearman of the pessimistic ensemble score on the **validation** anchors (real and dreamed futures averaged). It picks the smallest run within `TOLERANCE` (default 0.01) of the best, writes `outputs/value_head/pusht_v2_384/sweep/summary.md`, and points `outputs/value_head/pusht_v2_384/selected` at the chosen run. Only the selected head is then evaluated on the test anchors, with the full gates (`reports/value_head_selected.md`). Test scores of the other sizes are listed for reference and never used to choose.

Compare `value_head_selected.md` with `global_latent.md`. The head is worth taking to the closed loop if:
- T1 and T2 Spearman with `G_out` are clearly higher, with CIs that don't overlap;
- the T3 realized gain is positive;
- T4 shows no agent-over-goal hack.

### 7. Closed loop with the value head

```bash
PHASE=tune sbatch slurm/a100/06_closed_loop.sh
```

This runs 7 array tasks, one per condition: `baseline`, `null_refine`, `refine`, `policy_best_of_n`, `random_perturb`, `resample` and `oracle_best_of_n`. The tuning phase uses seeds 5000 to 5199.

The trigger and acceptance defaults (`--theta 0.8`, `--accept_margin`) were set for the old calibrated reward. The value head predicts coverage, so retune them on these seeds: pass the values with `CL_ARGS`, e.g. `CL_ARGS="--theta 0.7 --accept_margin 0.02"`, and analyse after every round.

```bash
PHASE=tune sbatch slurm/a100/07_closed_loop_analyze.sh
```

Check that `null_refine` matches `baseline` on every seed; any difference means GPU nondeterminism.

When every setting is frozen, run the final evaluation **once**, on seeds 1000 to 1299:

```bash
PHASE=final CL_ARGS="<the frozen values>" sbatch slurm/a100/06_closed_loop.sh
```

```bash
PHASE=final sbatch slurm/a100/07_closed_loop_analyze.sh
```

The primary comparison is refine versus baseline (exact McNemar); the other comparisons get a Holm correction. With 300 paired seeds, only effects of about 10 percentage points or more are reliably detectable.

About 2 to 6 GPU-hours per condition and phase.

## 8. LIBERO: Robometer first steps

Robometer-4B is about 9 GB in bf16 and fits easily on an A100.

```bash
sbatch slurm/a100/10_robometer_t0.sh
```

This is gate T0 on real LIBERO episodes, run with both image orientations. Choose the orientation with the higher AUROC and the larger wrong-instruction drop (`outputs/robometer_gate/t0/t0_flip_{none,180}_summary.json`). Then label the datasets for the value head:

```bash
IMAGE_FLIP=<none or 180> sbatch slurm/a100/11_teacher_labels.sh
```

Before labelling, regenerate the LIBERO failure dataset if it was built before the init-state fix (PR #4). Otherwise every failure episode of a task starts from the same state.

Robometer needs no world model, so these two steps can run at any time. Gate T1 (ranking on real branched LIBERO futures), the LIBERO value head and the LIBERO closed loop wait for a LIBERO world model and the integration work listed at the top.

## Troubleshooting

- **`data.frame_indices=[...] but the harness scored [...]`:** the head config names a different dream frame than the harness used. Leave `data.frame_indices=auto`.

- **`ProvenanceMismatch` when loading a value head:** the head was trained against another world-model checkpoint or other weights (EMA versus raw). Use the same `CKPT` and `WEIGHTS` as the harness run, or retrain the head.
- **`... differs from the dataset's ...` from the harness:** `evaluate` restores the dataset's recorded Euler steps and scored frame; don't pass different ones.
- **A resumed closed-loop run refuses to start:** the arguments changed since the episodes in that directory were written. Use a new `--output_dir`, or `--force_resume` if the change is intended.
- **EGL errors in LIBERO jobs:** the node needs `libEGL`; try `MUJOCO_GL=osmesa` if EGL is unavailable (slower).
- **Hugging Face downloads fill the home quota:** set `HF_HOME` to a scratch or project filesystem before submitting.
