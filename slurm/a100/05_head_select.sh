#!/bin/bash
#SBATCH --job-name=hal_head_select
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Pick the head size on the validation anchors (smallest config within
# TOLERANCE of the best val within-anchor Spearman), copy it to
# $HEADS/selected, and run the full test-split gate table on it once.
source slurm/a100/common.sh
$RUN python scripts/summarize_head_sweep.py "$HEADS/sweep" --tolerance "${TOLERANCE:-0.01}" \
    --link "$HEADS/selected"
$RUN python scripts/branching_validation.py evaluate \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --reward value_head --value_head "$HEADS/selected/value_head.pt" --report_name value_head_selected \
    --split test --gradient_refine --probes "${PROBES:-20}" --device cuda
