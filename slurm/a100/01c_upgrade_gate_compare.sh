#!/bin/bash
#SBATCH --job-name=hal_gate_cmp
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=slurm/outputs/%j_%x.out
# Pass: the post-upgrade success rate lies in the exact binomial 95% CI of the
# pre-upgrade run. CPU only.
source slurm/a100/common.sh
G=eval_output/upgrade_gate
POST=$($RUN python -c "import json; print(json.load(open('$G/post_upgrade/results.json'))['aggregate']['success_rate'])")
$RUN python scripts/closed_loop_gates.py --gate baseline_rate \
    --results $G/pre_upgrade/results.json --reference_success "$POST"
$RUN python scripts/analyze_closed_loop.py $G/pre_upgrade/results.json $G/post_upgrade/results.json \
    --primary pre_upgrade post_upgrade --output_dir $G/analysis
