#!/bin/bash
#SBATCH --job-name=hal_libero_select
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Pick the LIBERO head size on the validation anchors, link it to
# $HEADS/selected, and run its test-split gate table once, with the gradient
# gate in the simulator (T4 probes do not exist on LIBERO and are skipped).
source slurm/a100/common_libero.sh
$RUN python scripts/summarize_head_sweep.py "$HEADS/sweep" --tolerance "${TOLERANCE:-0.01}" \
    --link "$HEADS/selected"
$RUN python scripts/branching_validation.py evaluate \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --reward value_head --value_head "$HEADS/selected/value_head.pt" --report_name value_head_selected \
    --split test --gradient_refine --device cuda
