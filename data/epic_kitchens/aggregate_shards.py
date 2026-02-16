#!/usr/bin/env python
"""Aggregate EPIC-KITCHENS shards into a single dataset.

After running distributed conversion with slurm_port_epic_kitchens.py,
use this script to merge all shards into a single dataset.

Usage:
    python aggregate_shards.py \
        --repo_id user/epic_kitchens_lerobot \
        --num_shards 20 \
        --output_repo_id user/epic_kitchens_lerobot_full
"""

import argparse
import logging

from lerobot.datasets.aggregate import aggregate_datasets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Aggregate EPIC-KITCHENS shards")
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Base repo ID used during sharded conversion (without _shard_N suffix)",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        required=True,
        help="Number of shards to aggregate",
    )
    parser.add_argument(
        "--output_repo_id",
        type=str,
        required=True,
        help="Output repo ID for the aggregated dataset",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Push aggregated dataset to HuggingFace Hub",
    )

    args = parser.parse_args()

    # Build list of shard repo IDs
    shard_repo_ids = [f"{args.repo_id}_shard_{i}" for i in range(args.num_shards)]

    logging.info(f"Aggregating {len(shard_repo_ids)} shards into {args.output_repo_id}")
    for repo_id in shard_repo_ids:
        logging.info(f"  - {repo_id}")

    # Aggregate datasets
    aggregate_datasets(shard_repo_ids, args.output_repo_id)

    logging.info(f"Aggregation complete! Dataset saved to: {args.output_repo_id}")

    if args.push_to_hub:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        logging.info("Pushing to HuggingFace Hub...")
        dataset = LeRobotDataset(args.output_repo_id)
        dataset.push_to_hub(
            tags=["epic-kitchens", "epic-kitchens-100", "egocentric", "kitchen", "aggregated"],
            private=False,
        )
        logging.info("Push complete!")


if __name__ == "__main__":
    main()