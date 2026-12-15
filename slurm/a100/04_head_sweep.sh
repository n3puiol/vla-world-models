#!/bin/bash
#SBATCH --job-name=hal_head_sweep
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-13
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# Value-head size sweep: train one ensemble per configuration on the harness
# data, then score it on the cached harness candidates (T1/T2, no simulator).
# Selection happens in 05_head_select.sh on the VALIDATION anchors only.
#   tasks 0-11 : d_model {32,64,128} x n_layers {1,2} x token_patch {1,2}, 5 separate heads
#   tasks 12-13: shared trunk with 5 output heads at d_model 64 and 128 (2 layers, patch 1)
source slurm/a100/common.sh
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
if (( i < 12 )); then
    D=(32 32 32 32 64 64 64 64 128 128 128 128); L=(1 1 2 2 1 1 2 2 1 1 2 2); P=(1 2 1 2 1 2 1 2 1 2 1 2)
    d=${D[$i]}; l=${L[$i]}; p=${P[$i]}; shared=false
else
    d=$(( i == 12 ? 64 : 128 )); l=2; p=1; shared=true
fi
sfx=""; [[ $shared == true ]] && sfx=_shared
NAME="head_d${d}_l${l}_p${p}${sfx}"
OUT="$HEADS/sweep/$NAME"
$RUN python -m reward.train_value_head \
    "data.tables=[$HARNESS/candidates.parquet]" \
    world_model.checkpoint="$CKPT" world_model.use_ema="$USE_EMA" \
    model.d_model="$d" model.n_layers="$l" model.token_patch="$p" ensemble.shared_trunk="$shared" \
    output_dir="$OUT" device=cuda ${HEAD_OVERRIDES:-}
$RUN python scripts/branching_validation.py evaluate \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --reward value_head --value_head "$OUT/value_head.pt" --report_name "$NAME" \
    --split val --device cuda
