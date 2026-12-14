#!/bin/bash
#SBATCH --job-name=hal_harness_eval0
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Gate table T0-T4 for the CURRENT reward (GlobalLatentReward) on the test
# anchors, calibrated for the same world model by 02c: the number every new
# reward has to beat.
source slurm/a100/common.sh
test -f "$EMB/calibration.json" || { echo "missing $EMB/calibration.json: run 02c_reward_calibration.sh"; exit 1; }
test -f "$HARNESS/candidates.parquet" || { echo "missing $HARNESS/candidates.parquet: rerun 02b with --array=0"; exit 1; }
$RUN python scripts/branching_validation.py evaluate \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --reward global_latent --embeddings_dir "$EMB" \
    --split test --gradient_refine --probes "${PROBES:-20}" --device cuda
