#!/bin/bash
#SBATCH --job-name=hal_setup
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Sync the uv environment and run the CPU test suite on a GPU node.
# Run once per checkout (or after pulling a change to uv.lock).
source slurm/a100/common.sh

uv sync --locked
$RUN python -c "import torch, lerobot, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.version.cuda, '| lerobot', lerobot.__version__, '| transformers', transformers.__version__)"
$RUN python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available: check the driver supports CUDA 12.8 wheels'"
$RUN pytest -q tests
