#!/bin/bash
#SBATCH --job-name=hal_libero_sweep
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-5
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# LIBERO value-head size sweep (configs/reward/libero_head.yaml: instruction
# embedding, 28x28x4 SD-VAE latents merged 2x2 into 14x14 tokens), trained on
# the LIBERO harness, scored on the cached validation candidates.
#   tasks 0-5: d_model {32, 64, 128} x n_layers {1, 2}, 5 separate heads each
# The text encoder (all-MiniLM-L6-v2, ~90 MB) downloads on first use.
source slurm/a100/common_libero.sh
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
D=(32 32 64 64 128 128); L=(1 2 1 2 1 2)
d=${D[$i]}; l=${L[$i]}
NAME="head_d${d}_l${l}_p2"
OUT="$HEADS/sweep/$NAME"
# shellcheck disable=SC2086
$RUN python -m reward.train_value_head --config-name libero_head \
    "data.tables=[$HARNESS/candidates.parquet]" \
    world_model.checkpoint="$CKPT" world_model.use_ema="$USE_EMA" \
    model.d_model="$d" model.n_layers="$l" \
    output_dir="$OUT" device=cuda hydra.run.dir="$OUT/hydra" ${HEAD_OVERRIDES:-}
$RUN python scripts/branching_validation.py evaluate \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --reward value_head --value_head "$OUT/value_head.pt" --report_name "$NAME" \
    --split val --device cuda
