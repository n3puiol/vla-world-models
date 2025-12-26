"""Compute normalization statistics for a LeRobot dataset.

This script computes the mean and standard deviation of state and action data
in the dataset and saves them to a JSON file for use during training.

Usage:
    python scripts/compute_norm_stats.py --repo-id <repo_id> --output-dir <output_dir>
    python scripts/compute_norm_stats.py --repo-id lerobot/aloha_sim_transfer_cube_human --output-dir assets/aloha
"""

import argparse
import json
import pathlib

import numpy as np
import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from data import RunningStats, ObservationMapping


def compute_norm_stats(
    repo_id: str,
    output_dir: str,
    obs_mapping: ObservationMapping | None = None,
    max_samples: int | None = None,
    batch_size: int = 256,
) -> None:
    """Compute and save normalization statistics for a dataset.

    Args:
        repo_id: The HuggingFace repo ID of the LeRobot dataset.
        output_dir: Directory to save the norm_stats.json file.
        obs_mapping: Observation key mapping. Uses defaults if None.
        max_samples: Maximum number of samples to process. None for all.
        batch_size: Number of samples to process per batch for progress bar.
    """
    if obs_mapping is None:
        obs_mapping = ObservationMapping()

    print(f"Loading dataset: {repo_id}")
    dataset = LeRobotDataset(repo_id)

    num_samples = len(dataset)
    if max_samples is not None:
        num_samples = min(num_samples, max_samples)

    print(f"Computing statistics over {num_samples} samples...")

    state_stats = RunningStats()
    action_stats = RunningStats()

    for i in tqdm.tqdm(range(num_samples), desc="Computing stats"):
        sample = dataset[i]

        # Get state and action values
        state = np.asarray(sample[obs_mapping.state])
        action = np.asarray(sample[obs_mapping.action])

        # Flatten if needed (handle sequence dimensions)
        if state.ndim > 1:
            state = state.reshape(-1, state.shape[-1])
        else:
            state = state.reshape(1, -1)

        if action.ndim > 1:
            action = action.reshape(-1, action.shape[-1])
        else:
            action = action.reshape(1, -1)

        state_stats.update(state)
        action_stats.update(action)

    # Get final statistics
    state_mean, state_std = state_stats.get_statistics()
    action_mean, action_std = action_stats.get_statistics()

    # Build the output structure
    norm_stats = {
        "norm_stats": {
            "state": {
                "mean": state_mean.tolist(),
                "std": state_std.tolist(),
            },
            "actions": {
                "mean": action_mean.tolist(),
                "std": action_std.tolist(),
            },
        }
    }

    # Save to file
    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stats_file = output_path / "norm_stats.json"

    with open(stats_file, "w") as f:
        json.dump(norm_stats, f, indent=2)

    print(f"\nStatistics saved to: {stats_file}")
    print(f"  State shape: {state_mean.shape}, Action shape: {action_mean.shape}")
    print(f"  State mean range: [{state_mean.min():.4f}, {state_mean.max():.4f}]")
    print(f"  State std range: [{state_std.min():.4f}, {state_std.max():.4f}]")
    print(f"  Action mean range: [{action_mean.min():.4f}, {action_mean.max():.4f}]")
    print(f"  Action std range: [{action_std.min():.4f}, {action_std.max():.4f}]")


def main():
    parser = argparse.ArgumentParser(
        description="Compute normalization statistics for a LeRobot dataset."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="HuggingFace repo ID of the LeRobot dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save norm_stats.json",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (default: all)",
    )
    parser.add_argument(
        "--state-key",
        type=str,
        default="observation.state",
        help="Key for state observations in the dataset",
    )
    parser.add_argument(
        "--action-key",
        type=str,
        default="action",
        help="Key for actions in the dataset",
    )

    args = parser.parse_args()

    obs_mapping = ObservationMapping(
        state=args.state_key,
        action=args.action_key,
    )

    compute_norm_stats(
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        obs_mapping=obs_mapping,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()