# Enhancing Vision-Language-Action Policies with Generative World Models for Action Planning and Refinement 

A latent **world model** (video predictor) for robot manipulation, plus a
**reward estimator** and a closed-loop **planning-and-refinement** loop. Given a
short history of frames and a sequence of actions, the predictor "dreams" the
future — the frames the robot would observe if it executed those actions — and a
reward model scores those dreams so an action chunk can be refined before it is
executed.

The model is trained and evaluated across several manipulation domains:
**PushT**, **Meta-World**, **LIBERO**, and **DROID**. Image conditioning uses
DINO / VJEPA2 encoders, and future frames are generated with a diffusion
transformer (DiT) over latents.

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
| `docs/` | Architecture, configuration, getting-started, and usage docs |

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

### `lerobot` dependency

The project depends on a local, editable checkout of `lerobot` at `./lerobot`
(configured in `pyproject.toml` under `[tool.uv.sources]`). Clone it into the
repo root before syncing:

```bash
git clone https://github.com/huggingface/lerobot.git lerobot
```

`lerobot/` (and an optional `vjepa2/` encoder checkout) are git-ignored so they
are never committed into this repo.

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

```bash
# Closed-loop planning-and-refinement (Algorithm 1) on PushT:
# baseline vs refine vs best-of-N, on paired seeds
python scripts/closed_loop_eval.py ...
python scripts/analyze_closed_loop.py   # exact McNemar test on the results
```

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
conda create -n hallucinator python=3.11
conda activate hallucinator
pip install -e .
```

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
