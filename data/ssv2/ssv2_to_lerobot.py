"""Convert Something-Something V2 dataset to LeRobot format.

This script converts the SSV2 dataset into the LeRobot format using the
official LeRobot API (LeRobotDataset.create, add_frame, save_episode, finalize).

Usage:
    python ssv2_to_lerobot.py --data_dir /path/to/ssv2 --repo_id user/ssv2_lerobot
"""

import argparse
import fcntl
import json
import logging
import os
import tarfile
import time
import zipfile
from pathlib import Path

# Suppress SVT encoder and FFmpeg logs before importing anything that might use it
os.environ["SVT_LOG"] = "0"
os.environ["SVT_LOG_LEVEL"] = "0"
os.environ["FFREPORT"] = ""
os.environ["AV_LOG_FORCE_NOCOLOR"] = "1"
os.environ["LIBAV_LOG_LEVEL"] = "quiet"

import av

av.logging.set_level(av.logging.PANIC)

import cv2
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

logging.basicConfig(level=logging.INFO)

SSV2_FPS = 12
SSV2_ROBOT_TYPE = "unknown"
SSV2_IMAGE_HEIGHT = 224
SSV2_IMAGE_WIDTH = 224
SSV2_SHARDS = 220


def get_features() -> dict:
    """Get feature definitions. Use video=False for faster conversion (no encoding)."""
    return {
        "observation.images.image": {
            "dtype": "video",
            "shape": (SSV2_IMAGE_HEIGHT, SSV2_IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
    }


def load_annotations(labels_path: str) -> dict:
    """Load annotations from the labels directory."""
    annotations = {}

    for split in ["train", "validation", "test"]:
        json_path = os.path.join(labels_path, "labels", f"{split}.json")
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    video_id = item["id"]
                    if "label" in item:
                        label_text = item["label"]
                    elif "template" in item:
                        label_text = item["template"].replace("[", "").replace("]", "")
                    else:
                        label_text = ""

                    annotations[video_id] = {
                        "split": split,
                        "label": label_text,
                        "placeholders": item.get("placeholders", []),
                    }

    # Load test answers if available
    test_answers_path = os.path.join(labels_path, "labels", "test-answers.csv")
    if os.path.exists(test_answers_path):
        with open(test_answers_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(";")
                if len(parts) >= 2:
                    video_id, label = parts[0], parts[1]
                    if video_id in annotations:
                        annotations[video_id]["label"] = label

    return annotations


def decode_video(video_path: str, target_height: int, target_width: int):
    """Decode a single video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w, _ = frame.shape

        # Pad frame if smaller than target dimensions
        if h < target_height or w < target_width:
            pad_h = max(0, target_height - h)
            pad_w = max(0, target_width - w)
            top = pad_h // 2
            bottom = pad_h - top
            left = pad_w // 2
            right = pad_w - left
            frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            h, w, _ = frame.shape

        # Center crop
        start_x = (w - target_width) // 2
        start_y = (h - target_height) // 2
        frame = frame[start_y:start_y + target_height, start_x:start_x + target_width]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    return frames


def get_video_ids_from_tar(tar_path: Path, annotations: dict) -> list[str]:
    """Get list of video IDs from tar that are in annotations."""
    video_ids = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                video_id = os.path.splitext(os.path.basename(member.name))[0]
                if video_id in annotations:
                    video_ids.append(video_id)
    return video_ids


def extract_video_batch(tar_path: Path, extract_dir: Path, video_ids: set[str]) -> dict[str, Path]:
    """Extract a batch of videos from tar.gz, returning mapping of video_id to path."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted = {}

    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                member_video_id = os.path.splitext(os.path.basename(member.name))[0]
                if member_video_id in video_ids:
                    # Extract to flat directory
                    filename = os.path.basename(member.name)
                    member.name = filename
                    tar.extract(member, extract_dir)
                    extracted[member_video_id] = extract_dir / filename
                    # Early exit if we found all videos in this batch
                    if len(extracted) == len(video_ids):
                        break
    return extracted


def cleanup_video(video_path: Path):
    """Remove extracted video file."""
    if video_path.exists():
        video_path.unlink()


def validate_dataset(repo_id):
    """Sanity check that ensure meta data can be loaded and all files are present."""
    meta = LeRobotDatasetMetadata(repo_id)

    if meta.total_episodes == 0:
        raise ValueError("Number of episodes is 0.")

    for ep_idx in range(meta.total_episodes):
        data_path = meta.root / meta.get_data_file_path(ep_idx)

        if not data_path.exists():
            raise ValueError(f"Parquet file is missing in: {data_path}")

        for vid_key in meta.video_keys:
            vid_path = meta.root / meta.get_video_file_path(ep_idx, vid_key)
            if not vid_path.exists():
                raise ValueError(f"Video file is missing in: {vid_path}")


def port_ssv2(
        data_dir: Path,
        repo_id: str,
        push_to_hub: bool = False,
        split_filter: str | None = None,
        max_episodes: int | None = None,
        use_extracted: bool = False,
        batch_size: int = 1000,
        num_shards: int | None = None,
        shard_index: int | None = None,
):
    """
    Convert Something-Something V2 dataset to LeRobot format.

    Videos are extracted in batches to balance speed vs file system limits.
    Use --use_extracted to skip extraction if videos are already extracted.

    Args:
        data_dir: Directory containing labels.zip and 20bn-something-something-v2.tar.gz
        repo_id: Repository identifier (e.g., user/dataset_name)
        push_to_hub: Whether to upload to HuggingFace Hub
        split_filter: Optional filter for split (train/validation/test)
        max_episodes: Maximum number of episodes to convert (for testing)
        use_extracted: Use already extracted videos from videos_extracted directory
        batch_size: Number of videos to extract at a time (default 1000)
        num_shards: Number of shards for distributed processing (for Slurm)
        shard_index: Index of this shard (0 to num_shards-1)
    """
    labels_zip_path = data_dir / "labels.zip"
    videos_tar_path = data_dir / "20bn-something-something-v2.tar.gz"

    if not labels_zip_path.exists():
        raise FileNotFoundError(f"labels.zip not found in {data_dir}")
    if not videos_tar_path.exists():
        raise FileNotFoundError(f"20bn-something-something-v2.tar.gz not found in {data_dir}")

    # Extract labels with file lock to prevent race conditions in distributed mode
    labels_extract_dir = data_dir / "labels_extracted"
    labels_done_marker = data_dir / "labels_extracted.done"
    labels_lock_file = data_dir / "labels_extracted.lock"

    # Use file lock to ensure only one worker extracts labels
    with open(labels_lock_file, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            if not labels_done_marker.exists():
                logging.info("Extracting labels...")
                labels_extract_dir.mkdir(exist_ok=True)
                with zipfile.ZipFile(labels_zip_path, "r") as zip_ref:
                    zip_ref.extractall(labels_extract_dir)
                labels_done_marker.touch()
            else:
                logging.info("Labels already extracted, skipping...")
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)

    annotations = load_annotations(str(labels_extract_dir))
    logging.info(f"Loaded {len(annotations)} annotations")

    # Filter by split if specified
    if split_filter:
        annotations = {
            k: v for k, v in annotations.items() if v["split"] == split_filter
        }
        logging.info(f"Filtered to {len(annotations)} annotations for split: {split_filter}")

    # Use worker-specific extract directory to avoid race conditions in distributed mode
    if num_shards is not None and shard_index is not None:
        videos_extract_dir = data_dir / f"videos_extracted_shard_{shard_index}"
    else:
        videos_extract_dir = data_dir / "videos_extracted"

    # Check for pre-extracted videos or scan tar
    if use_extracted and videos_extract_dir.exists():
        logging.info(f"Using pre-extracted videos from {videos_extract_dir}")
        video_paths = {}
        for video_file in videos_extract_dir.glob("*.webm"):
            video_id = video_file.stem
            if video_id in annotations:
                video_paths[video_id] = video_file
        video_ids = list(video_paths.keys())
        logging.info(f"Found {len(video_ids)} pre-extracted videos")
    else:
        logging.info("Scanning tar archive for video IDs...")
        video_ids = get_video_ids_from_tar(videos_tar_path, annotations)
        video_paths = None  # Will extract one at a time
        logging.info(f"Found {len(video_ids)} videos to process")

    # Limit if max_episodes specified
    if max_episodes is not None:
        video_ids = video_ids[:max_episodes]

    # Shard the video_ids if sharding is enabled
    if num_shards is not None and shard_index is not None:
        if shard_index >= num_shards:
            raise ValueError(f"Shard index {shard_index} >= num_shards {num_shards}")
        # Sort video_ids for deterministic sharding across workers
        video_ids = sorted(video_ids)
        # Each shard gets every num_shards-th video starting from shard_index
        video_ids = video_ids[shard_index::num_shards]
        logging.info(f"Shard {shard_index}/{num_shards}: processing {len(video_ids)} videos")
        # Also filter video_paths if in pre-extracted mode
        if video_paths is not None:
            video_ids_set = set(video_ids)
            video_paths = {k: v for k, v in video_paths.items() if k in video_ids_set}
            batch_size = len(video_ids)  # Process all in one go for this shard

    # Create extract directory if needed
    videos_extract_dir.mkdir(parents=True, exist_ok=True)

    # Create LeRobot dataset
    features = get_features()
    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=SSV2_ROBOT_TYPE,
        fps=SSV2_FPS,
        features=features,
    )

    start_time = time.time()
    episode_count = 0
    skipped_count = 0

    # Process in batches if not using pre-extracted videos
    if video_paths is not None:
        # Pre-extracted mode: process all at once
        for video_id in tqdm(video_ids, desc="Converting episodes"):
            video_path = video_paths.get(video_id)
            if video_path is None:
                logging.warning(f"Could not find video {video_id}")
                skipped_count += 1
                continue

            frames = decode_video(
                video_path=str(video_path),
                target_height=SSV2_IMAGE_HEIGHT,
                target_width=SSV2_IMAGE_WIDTH,
            )

            if frames is None or len(frames) == 0:
                skipped_count += 1
                continue

            for frame in frames:
                lerobot_dataset.add_frame({
                    "observation.images.image": frame,
                    "task": annotations[video_id]["label"],
                })

            lerobot_dataset.save_episode()
            episode_count += 1
    else:
        # Batch extraction mode: extract N videos, process, cleanup, repeat
        num_batches = (len(video_ids) + batch_size - 1) // batch_size
        logging.info(f"Processing {len(video_ids)} videos in {num_batches} batches of up to {batch_size}")

        with tqdm(total=len(video_ids), desc="Converting episodes") as pbar:
            for batch_idx in range(num_batches):
                batch_start = batch_idx * batch_size
                batch_end = min(batch_start + batch_size, len(video_ids))
                batch_video_ids = video_ids[batch_start:batch_end]

                # Extract this batch
                logging.info(f"Extracting batch {batch_idx + 1}/{num_batches} ({len(batch_video_ids)} videos)...")
                batch_paths = extract_video_batch(
                    videos_tar_path, videos_extract_dir, set(batch_video_ids)
                )

                # Process each video in the batch
                for video_id in batch_video_ids:
                    video_path = batch_paths.get(video_id)
                    if video_path is None:
                        logging.warning(f"Could not extract video {video_id}")
                        skipped_count += 1
                        pbar.update(1)
                        continue

                    frames = decode_video(
                        video_path=str(video_path),
                        target_height=SSV2_IMAGE_HEIGHT,
                        target_width=SSV2_IMAGE_WIDTH,
                    )

                    # Cleanup this video immediately after decoding
                    cleanup_video(video_path)

                    if frames is None or len(frames) == 0:
                        skipped_count += 1
                        pbar.update(1)
                        continue

                    for frame in frames:
                        lerobot_dataset.add_frame({
                            "observation.images.image": frame,
                            "task": annotations[video_id]["label"],
                        })

                    lerobot_dataset.save_episode()
                    episode_count += 1
                    pbar.update(1)

    # Finalize dataset
    logging.info("Finalizing dataset...")
    lerobot_dataset.finalize()

    elapsed = time.time() - start_time
    logging.info(f"Conversion complete!")
    logging.info(f"  Total episodes: {episode_count}")
    logging.info(f"  Skipped: {skipped_count}")
    logging.info(f"  Time elapsed: {elapsed:.1f}s")
    logging.info(f"  Speed: {episode_count / elapsed:.2f} episodes/s")

    # Validate dataset
    logging.info("Validating dataset...")
    validate_dataset(repo_id)
    logging.info("Dataset validation complete.")

    # Clean up extracted videos only if we weren't using pre-extracted videos
    if not use_extracted and videos_extract_dir.exists():
        logging.info("Cleaning up extracted videos...")
        for video_file in videos_extract_dir.glob("*.webm"):
            video_file.unlink()

    if push_to_hub:
        logging.info("Pushing to HuggingFace Hub...")
        lerobot_dataset.push_to_hub(
            tags=["ssv2", "something-something-v2"],
            private=False,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Convert Something-Something V2 to LeRobot format"
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Directory containing labels.zip and video tar file",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Repository identifier (e.g., user/ssv2_lerobot)",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Upload to HuggingFace Hub",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "validation", "test"],
        help="Only convert a specific split",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to convert (for testing)",
    )
    parser.add_argument(
        "--use_extracted",
        action="store_true",
        help="Use already extracted videos from videos_extracted directory (faster for re-runs)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="Number of videos to extract at a time (default 1000). Higher = faster but more disk space.",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards for distributed processing (for Slurm).",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=None,
        help="Index of this shard (0 to num_shards-1).",
    )

    args = parser.parse_args()

    port_ssv2(
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        push_to_hub=args.push_to_hub,
        split_filter=args.split,
        max_episodes=args.max_episodes,
        use_extracted=args.use_extracted,
        batch_size=args.batch_size,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )


if __name__ == "__main__":
    main()
