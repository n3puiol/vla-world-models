# Enhancing Vision-Language-Action Policies with Generative World Models for Action Planning and Refinement 

A latent **world model** (video predictor) for robot manipulation, plus a
**reward estimator** and a closed-loop **planning-and-refinement** loop. Given a
short history of frames and a sequence of actions, the predictor "dreams" the
future — the frames the robot would observe if it executed those actions — and a
reward model scores those dreams so an action chunk can be refined before it is
executed.

The model is trained and evaluated across several manipulation domains:
**PushT**, **Meta-World**, **LIBERO**, and **DROID**. Frames are encoded into
latents (SD-VAE, or a small trainable CNN autoencoder for PushT), optionally with
V-JEPA 2 / DINOv3 video conditioning, and future latents are generated with a
diffusion transformer (DiT). Every PushT model used in the closed loop uses the
CNN encoder with `use_video_conditioning: false`.

### Predicted future frames vs. ground truth

Given five history frames and an action sequence, the world model dreams the
future frames the robot would observe. Each panel shows the shared history
(context) followed by the predicted future (bottom row) against the ground-truth
future (top row).

**PushT**
![PushT: predicted future frames vs. ground truth.](assets/pusht_prediction_vs_groundtruth.png)

**Meta-World**
![Meta-World: predicted future frames vs. ground truth.](assets/metaworld_prediction_vs_groundtruth.png)

**LIBERO**
![LIBERO: predicted future frames vs. ground truth.](assets/libero_prediction_vs_groundtruth.png)

**DROID**
![DROID: predicted future frames vs. ground truth.](assets/droid_prediction_vs_groundtruth.png)

## Repository layout

| Path | Contents |
|------|----------|
| `models/` | Predictor, DiT, encoders, tokenizer, fusion, config |
| `data/` | LeRobot dataset loaders + dataset-porting pipelines (epic_kitchens, ego_exo, ssv2, libero, …) |
| `reward/` | Reward estimation: goal embeddings, latent reward, evaluation/plots |
| `scripts/` | Training, evaluation, inference, and video-comparison entrypoints |
| `configs/` | Hydra configs — top-level experiment configs plus `model/` and `training/` groups |
| `slurm/scripts/` | SLURM launchers (see `slurm/scripts/train/` for per-dataset training jobs) |
| `slurm/a100/` | A100 pipeline for the reward work (upgrade gate, branching harness, value-head sweep, closed loop, Robometer); see its README |
| `docs/` | Architecture, configuration, getting-started, and usage docs |

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) and Python 3.12
(`.python-version`):

```bash
uv sync
```

### `lerobot` dependency

`pyproject.toml` installs **lerobot 0.7.1** from the `v0.7.1` git tag (under
`[tool.uv.sources]`, commit pinned in `uv.lock`), with the extras the repo uses:
`dataset`, `diffusion` and `pusht` (PushT closed loop), `libero` (the env; Linux
only), `pi` (pi0 / pi0.5), `smolvla`, `xvla` (encoders) and `robometer` (reward
judge). It brings transformers 5.22 and diffusers 0.39. No local checkout is
needed; a clone at `./lerobot` (git-ignored) is only useful for reading the source:

```bash
git clone --depth 1 --branch v0.7.1 https://github.com/huggingface/lerobot.git lerobot
```

`[tool.uv]` also pins torch to 2.10 (the lowest torch that imports lerobot 0.7.1's
policies; CUDA 12.8 wheels on Linux) with the matching TorchCodec 0.10, and
excludes the `pygame` distribution in favour of `pygame-ce`. The closed loop uses
lerobot internals (`policy._queues`, `diffusion._prepare_global_conditioning`,
`conditional_sample(..., generator=)`, the processor pipeline);
`tests/test_lerobot_api.py` checks each of them, and
`review/LEROBOT_UPGRADE.md` maps the APIs that changed since 0.4.3.

Every results, aggregate and calibration JSON records the lerobot version under
`provenance`.

Tests and lint (CPU only, no lerobot or model weights needed for the core tests):

```bash
uv run pytest
uv run ruff check
```

## Training

Training is driven by Hydra. The default entrypoint is `scripts/train.py`:

```bash
# Default training (default dataset + model)
uv run scripts/train.py

# Select a dataset experiment config
uv run scripts/train.py --config-name=libero
uv run scripts/train.py --config-name=metaworld
uv run scripts/train.py --config-name=pusht

# Override model and training config groups
uv run scripts/train.py model=small training=fast

# Override individual parameters
uv run scripts/train.py training.batch_size=16 model.hidden_size=512

# Resume / finetune from a checkpoint
uv run scripts/train.py --config-name=libero \
    training.resume=true \
    training.resume_checkpoint="path/to/checkpoint.pt"
```

### PushT v2 (post-review training run)

`configs/pusht_v2.yaml` (launcher `slurm/scripts/train/pusht_v2.sh`) turns on
every fix from `review/REPO_REVIEW.md` that needs retraining:

| Flag | v2 value | Legacy default | Review item |
|------|----------|----------------|-------------|
| `model.dim_aware_tokens` | `true` | `false` | 1.1: action/state tokens are no longer permutation invariant across dimensions |
| `history_offsets` / `future_offsets` / `action_offsets` | `[-12..0]` / `[3..15]` / `[0..12]` | `[-15..-3]` / `[0..12]` / `[0..12]` | 1.6: the history ends at the current frame; each predicted frame follows its action |
| `model.causal_action_conditioning` | `true` | `false` | 1.6: frame k is conditioned on actions 0..k only |
| `norm_override` | `[0, 512]` box | per-dataset hub stats | 1.7: one normalization for every PushT dataset, stored in the checkpoint |
| `training.val_fraction` | `0.05` | `0` | 2.8 / 1.10: episode-level held-out split, fixed-noise val loss, best checkpoint chosen on it |
| `training.mask_padded_future` | `true` | `false` | 1.12: no loss on out-of-episode future frames |
| `training.seed` | `0` | `0` (new) | 1.10: torch, numpy, random and the dataloader are seeded |
| `training.keep_best_only` | `false` | legacy deleted the previous best | 1.10 |
| `model.cnn_stats_mode` | `ema` | `freeze` | 1.13: CNN latent stats keep updating; their drift is logged |

Old checkpoints carry their own saved config, and every new field defaults to the
legacy behaviour, so they load and compute exactly as before. Resuming an old run
with a flipped flag raises instead of silently changing the model. LIBERO,
Meta-World and DROID configs turn on `dim_aware_tokens` for their next run (pass
`model.dim_aware_tokens=false` to resume an old run).

Ready-made SLURM launchers for each dataset live in
[`slurm/scripts/train/`](slurm/scripts/train/) (e.g. `libero.sh`, `meta.sh`,
`pusht.sh`, `droid.sh`).

### Preparing a LeRobot dataset

The loaders expect datasets in LeRobot **v3.0** format. If a dataset is only
available in v2.1, convert it with lerobot's built-in converter (requires
`lerobot>=0.4.0`):

```bash
python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
    --repo-id=<repo_id> --branch v2.1 --force-conversion --push-to-hub=false
```

## Evaluation & inference

```bash
# Predict future frames for a saved episode
python scripts/predictor_inference.py \
    --episode_path samples/episode_data.pt \
    --checkpoint_path checkpoints/<run>/checkpoint_latest.pt \
    --output_path samples/predictions.pt

# Visual comparison (predicted vs ground-truth latents/images) on a dataset
python scripts/evaluate.py --checkpoint <ckpt> --repo_id <repo_id> \
    --image_key observation.images.image --output_dir eval_output

# Full evaluation suite (PSNR/SSIM/LPIPS, FVD, reward, ablations)
python scripts/full_eval.py --checkpoint <ckpt> ...
```

Prediction quality is reported in both latent and image space and degrades
gracefully over the rollout horizon:

![PushT prediction metrics over the rollout horizon: latent-space MSE/cosine-sim/L1 and image-space MSE/PSNR/L1 across predicted timesteps.](assets/pusht_metrics_over_horizon.png)

### Closed-loop planning and refinement (PushT)

All world-model loaders share `models/checkpoint.py:load_predictor` (full saved
config, strict key check, EMA weights when present). The reward anchors are only
valid for the exact encoder weights they were computed with, so recalibrate for
each checkpoint (and weight choice) before evaluating; `calibration.json` stores
the checkpoint's state-dict hash and the evaluation refuses a mismatch.

```bash
# 1. Reward anchors + calibration for the pinned checkpoint (written atomically)
python scripts/recalibrate_reward_env.py \
    --checkpoint checkpoints/<run>/checkpoint_<step>.pt \
    --output_dir embeddings/<run>_step<step>

# 2. Conditions on paired seeds (same seed_base for every condition)
for c in baseline refine best_of_n null_refine resample policy_best_of_n oracle_best_of_n; do
    python scripts/closed_loop_eval.py --condition $c \
        --checkpoint checkpoints/<run>/checkpoint_<step>.pt \
        --embeddings_dir embeddings/<run>_step<step> \
        --seed_base 1000 --num_episodes 300 \
        --output_dir eval_output/closed_loop/<run>/$c
done
# random_perturb: set --random_accept_prob to the refine run's accept_fraction
# and --random_delta_file to the refine output dir (matched magnitudes)

# 3. Paired analysis: one primary comparison, Holm on the rest
python scripts/analyze_closed_loop.py eval_output/closed_loop/<run>/*/results.json \
    --primary baseline refine --output_dir eval_output/closed_loop/<run>/analysis
```

On the cluster, `CKPT_STEP=<step> bash slurm/submit_closed_loop_768.sh` submits
the recalibration job and every condition with `--dependency=afterok`.

Refinement defaults follow the review: only knots inside the executed window
are optimized (`--optimize_window executed`), the dreamed frame at the end of the
executed window is scored (`--reward_frame end_of_executed`), a normalized
gradient step with best-iterate selection replaces Adam
(`--optimizer sgd_normalized`), proposals are accepted on fresh noise draws
(`--accept_noise_draws 4 --accept_se_mult 2`), and the trigger compares two
dreamed frames (`--r_now_source dream0`). `--legacy_refinement` reproduces the
pre-review loop, so older runs stay explainable. `--log_realized` replays the
env to log realized versus predicted gains for accepted proposals.

**Seed convention.** Tune every hyperparameter (theta, margins, cooldown,
trust region, checkpoint) on seeds 5000-5199 (`--seed_base 5000
--num_episodes 200`), freeze them, and run the final evaluation once on seeds
1000-1299 (`--seed_base 1000`). Reward calibration uses seeds 9300+ and the
gates use 9100+ and 9200+, all disjoint. Report the number of configurations
tried. Gate 6 (`scripts/closed_loop_gates.py --gate baseline_rate`) checks the
baseline success rate against the policy's model card with an exact binomial CI.

### Qualitative rollout videos

Side-by-side videos of a **real rollout vs the world-model dream** can be
generated per domain:

```bash
python scripts/env_video_comparison.py       --checkpoint <pusht_ckpt> --seed 9000
python scripts/metaworld_video_comparison.py  --checkpoint <metaworld_ckpt>
python scripts/libero_video_comparison.py     --checkpoint <libero_ckpt> --episode_idx 0
```

## Cluster setup (Hábrók / conda)

`uv` can be problematic on the Hábrók cluster, so a conda environment is
supported instead:

```bash
module load Miniconda3/22.11.1-1
conda create -n hal python=3.12
conda activate hal
# pip ignores [tool.uv] (git tag source, torch pin, pygame exclusion): install the
# exact lock instead, exported on a machine that has uv
uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.lock.txt
pip install --no-deps -r requirements.lock.txt
pip install --no-deps -e . && pip install pytest ruff
```

The SLURM launchers activate the environment named `hal`.

Then submit jobs from the SLURM launchers, e.g.:

```bash
sbatch slurm/scripts/train/libero.sh
```

## Documentation

See [`docs/`](docs/) for more detail: [architecture](docs/architecture.md),
[configuration](docs/configuration.md), [getting started](docs/getting-started.md),
and [usage](docs/usage.md).

## Citation

The accompanying thesis is available [here](https://drive.google.com/file/d/1GPd9j3Z48e2N9xHHmYPcAeBT5MRorPF2/view?usp=sharing).

If you use this code, please cite the accompanying thesis:

```bibtex
@mastersthesis{vanstappen2026vla,
  author  = {Vanstappen, Louis},
  title   = {Enhancing Vision-Language-Action Policies with Generative World Models for Action Planning and Refinement},
  school  = {University of Groningen},
  year    = {2026},
  month   = jul,
  type    = {Master's thesis},
  address = {Groningen, The Netherlands},
  note    = {Supervisors: Prof. Dr. Hamidreza Kasaei and Dr. Qing Li}
}
```
