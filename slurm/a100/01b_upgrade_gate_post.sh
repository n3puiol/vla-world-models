#!/bin/bash
#SBATCH --job-name=hal_gate_post
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Phase 0.4: the same baseline on the upgraded stack (lerobot 0.7.1, torch 2.10),
# then the pi0.5 LIBERO smoke episode. Compare with 01c_upgrade_gate_compare.sh.
source slurm/a100/common.sh

mkdir -p eval_output/upgrade_gate
$RUN python scripts/closed_loop_eval.py --condition baseline --seed_base 5000 --num_episodes 100 \
    --label post_upgrade --output_dir eval_output/upgrade_gate/post_upgrade 2>&1 | tee eval_output/upgrade_gate_post.log
grep -q "processors=pretrained" eval_output/upgrade_gate_post.log \
    || echo "[gate] WARNING: policy processors were reconstructed, not loaded (review 1.14)"

$RUN python data/libero/vla/generate_episode.py --suite libero_10 --task_id 0 \
    --policy_path lerobot/pi05_libero_finetuned --control_mode relative --device cuda \
    --output_path eval_output/upgrade_gate/pi05_libero_10_task0.pt
