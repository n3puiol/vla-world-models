#!/usr/bin/env python
"""SLURM job submission script for distributed LIBERO conversion.

Submits multiple SLURM jobs to convert LIBERO-Cosmos-Policy in parallel shards.

Usage:
    python slurm_port_libero.py \
        --data_dir /path/to/all_episodes \
        --repo_id user/libero_cosmos_policy \
        --num_shards 20
"""

import argparse
import subprocess
from pathlib import Path

SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=libero_{shard_index}
#SBATCH --output=slurm/outputs/libero_%j_%x.out
#SBATCH --error=slurm/outputs/libero_%j_%x.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --ntasks=1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hallucinator

cd {project_dir}

python data/libero/libero_to_lerobot.py \\
    --data_dir {data_dir} \\
    --repo_id {repo_id}_shard_{shard_index} \\
    --fps {fps} \\
    --num_shards {num_shards} \\
    --shard_index {shard_index}{extra_args}
"""


def main():
    parser = argparse.ArgumentParser(description="Submit SLURM jobs for LIBERO conversion")
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to all_episodes directory")
    parser.add_argument("--repo_id", type=str, required=True, help="Base repo ID (shards will be suffixed)")
    parser.add_argument("--num_shards", type=int, default=20, help="Number of parallel shards")
    parser.add_argument("--fps", type=int, default=10, help="Output FPS (default: 10)")
    parser.add_argument("--suites", type=str, default=None, help="Comma-separated suite filter")
    parser.add_argument("--success_only", action="store_true", help="Only convert successful episodes")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without submitting")

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent.parent
    slurm_dir = project_dir / "slurm" / "scripts" / "libero"
    slurm_dir.mkdir(parents=True, exist_ok=True)

    # Build extra args string
    extra_args = ""
    if args.suites:
        extra_args += f" \\\n    --suites {args.suites}"
    if args.success_only:
        extra_args += " \\\n    --success_only"

    job_ids = []

    for shard_index in range(args.num_shards):
        script_content = SLURM_TEMPLATE.format(
            shard_index=shard_index,
            project_dir=project_dir,
            data_dir=args.data_dir,
            repo_id=args.repo_id,
            fps=args.fps,
            num_shards=args.num_shards,
            extra_args=extra_args,
        )

        script_path = slurm_dir / f"shard_{shard_index}.sh"
        script_path.write_text(script_content)

        if args.dry_run:
            print(f"Would submit: {script_path}")
        else:
            result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                job_ids.append(job_id)
                print(f"Submitted shard {shard_index}: job {job_id}")
            else:
                print(f"Failed to submit shard {shard_index}: {result.stderr}")

    if not args.dry_run and job_ids:
        print(f"\nSubmitted {len(job_ids)} jobs")
        print(f"Monitor with: squeue -u $USER")
        print(f"\nAfter completion, aggregate shards with:")
        print(f"  python data/libero/aggregate_shards.py \\")
        print(f"      --repo_id {args.repo_id} \\")
        print(f"      --num_shards {args.num_shards} \\")
        print(f"      --output_repo_id {args.repo_id}")


if __name__ == "__main__":
    main()
