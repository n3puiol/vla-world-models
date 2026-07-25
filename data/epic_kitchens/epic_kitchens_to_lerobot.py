"""Convert EPIC-KITCHENS-100 dataset to LeRobot format.

This script converts the EPIC-KITCHENS-100 dataset into the LeRobot format using the
official LeRobot API (LeRobotDataset.create, add_frame, save_episode, finalize).

Dataset structure expected (HuggingFace cached format):
    data_dir/
    ├── annotations/
    │   ├── EPIC_100_train.csv
    │   ├── EPIC_100_validation.csv
    │   └── EPIC_100_test_timestamps.csv
    ├── P01/
    │   ├── videos/
    │   │   ├── P01_101.MP4
    │   │   └── ...
    │   └── meta_data/
    ├── P02/
    │   └── ...
    └── ...

Not all annotation entries have corresponding video files — only those with video IDs
matching the P##_1## pattern have physical videos. Missing videos are automatically skipped.

Usage:
    python epic_kitchens_to_lerobot.py \
        --data_dir /path/to/hf/cache/datasets--awsaf49--epic_kitchens_100/snapshots/<hash> \
        --repo_id user/epic_kitchens_lerobot
"""

import argparse
import csv
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

# Suppress FFmpeg logs
os.environ["FFREPORT"] = ""
os.environ["AV_LOG_FORCE_NOCOLOR"] = "1"
os.environ["LIBAV_LOG_LEVEL"] = "quiet"

import av

av.logging.set_level(av.logging.PANIC)

import cv2
import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# EPIC-KITCHENS-100 constants
EPIC_FPS = 50  # Native FPS (will be subsampled)
TARGET_FPS = 12  # Output FPS (similar to SSv2)
EPIC_ROBOT_TYPE = "unknown"
EPIC_IMAGE_HEIGHT = 224
EPIC_IMAGE_WIDTH = 224
MIN_CLIP_FRAMES = 12  # Minimum frames per clip (1 second at 12fps)
MAX_CLIP_FRAMES = 180  # Maximum frames per clip (15 seconds at 12fps)


@dataclass
class ActionSegment:
    """Represents a single action segment from EPIC-KITCHENS."""

    narration_id: str
    participant_id: str
    video_id: str
    narration: str
    start_frame: int
    stop_frame: int
    verb: str
    noun: str
    verb_class: int
    noun_class: int


def get_features() -> dict:
    """Get feature definitions for LeRobot dataset."""
    return {
        "observation.images.image": {
            "dtype": "video",
            "shape": (EPIC_IMAGE_HEIGHT, EPIC_IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
    }


def load_annotations(annotations_path: Path, split: str = "train") -> list[ActionSegment]:
    """Load action annotations from CSV file.

    Args:
        annotations_path: Path to directory containing EPIC_100_*.csv files
        split: Which split to load ("train" or "validation")

    Returns:
        List of ActionSegment objects
    """
    csv_path = annotations_path / f"EPIC_100_{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Annotations not found: {csv_path}")

    segments = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            segment = ActionSegment(
                narration_id=row["narration_id"],
                participant_id=row["participant_id"],
                video_id=row["video_id"],
                narration=row["narration"],
                start_frame=int(row["start_frame"]),
                stop_frame=int(row["stop_frame"]),
                verb=row["verb"],
                noun=row["noun"],
                verb_class=int(row["verb_class"]),
                noun_class=int(row["noun_class"]),
            )
            segments.append(segment)

    logging.info(f"Loaded {len(segments)} action segments from {split} split")
    return segments


def find_video_path(data_dir: Path, video_id: str, split: str = "train") -> Path | None:
    """Find the video file path for a given video_id.

    Videos are organized as data_dir/{participant_id}/videos/{video_id}.MP4.
    Only video IDs matching the P##_1## pattern have physical files;
    annotations referencing other IDs will return None.

    Args:
        data_dir: Root dataset directory
        video_id: Video identifier from annotations (e.g., "P01_102")
        split: Data split (unused, kept for API compatibility)

    Returns:
        Path to video file or None if not found
    """
    participant_id = video_id.split("_")[0]

    possible_paths = [
        data_dir / participant_id / "videos" / f"{video_id}.MP4",
        data_dir / participant_id / "videos" / f"{video_id}.mp4",
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return None


def extract_clip_frames(
    video_path: Path,
    start_frame: int,
    stop_frame: int,
    target_height: int = EPIC_IMAGE_HEIGHT,
    target_width: int = EPIC_IMAGE_WIDTH,
    target_fps: int = TARGET_FPS,
    source_fps: int = EPIC_FPS,
) -> list[np.ndarray] | None:
    """Extract and preprocess frames from a video clip.

    Args:
        video_path: Path to video file
        start_frame: Starting frame index (at source FPS)
        stop_frame: Ending frame index (at source FPS)
        target_height: Output frame height
        target_width: Output frame width
        target_fps: Output frames per second
        source_fps: Source video FPS

    Returns:
        List of preprocessed frames (RGB, uint8) or None on error
    """
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logging.warning(f"Could not open video: {video_path}")
            return None

        # Get actual video FPS
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if actual_fps > 0:
            source_fps = actual_fps

        # Calculate frame skip for target FPS
        frame_skip = max(1, int(round(source_fps / target_fps)))

        # Seek to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        current_frame = start_frame

        while current_frame <= stop_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Only keep every frame_skip-th frame
            if (current_frame - start_frame) % frame_skip == 0:
                # Resize and center crop
                frame = preprocess_frame(frame, target_height, target_width)
                frames.append(frame)

            current_frame += 1

            # Safety limit
            if len(frames) >= MAX_CLIP_FRAMES:
                break

        cap.release()

        if len(frames) < MIN_CLIP_FRAMES:
            return None

        return frames

    except Exception as e:
        logging.warning(f"Error extracting frames from {video_path}: {e}")
        return None


def preprocess_frame(
    frame: np.ndarray,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Preprocess a single frame: resize, center crop, convert to RGB.

    Args:
        frame: Input BGR frame from OpenCV
        target_height: Target height
        target_width: Target width

    Returns:
        Preprocessed RGB frame
    """
    h, w = frame.shape[:2]

    # Compute scale to make smallest dimension match target
    scale = max(target_height / h, target_width / w)
    new_h, new_w = int(h * scale), int(w * scale)

    # Resize
    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Center crop
    start_y = (new_h - target_height) // 2
    start_x = (new_w - target_width) // 2
    frame = frame[start_y : start_y + target_height, start_x : start_x + target_width]

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return frame


def validate_dataset(repo_id: str):
    """Validate the created dataset."""
    meta = LeRobotDatasetMetadata(repo_id)

    if meta.total_episodes == 0:
        raise ValueError("Number of episodes is 0.")

    for ep_idx in range(min(10, meta.total_episodes)):  # Check first 10
        data_path = meta.root / meta.get_data_file_path(ep_idx)
        if not data_path.exists():
            raise ValueError(f"Parquet file is missing: {data_path}")

        for vid_key in meta.video_keys:
            vid_path = meta.root / meta.get_video_file_path(ep_idx, vid_key)
            if not vid_path.exists():
                raise ValueError(f"Video file is missing: {vid_path}")


def port_epic_kitchens(
    data_dir: Path,
    repo_id: str,
    push_to_hub: bool = False,
    split: str = "train",
    max_episodes: int | None = None,
    num_shards: int | None = None,
    shard_index: int | None = None,
    min_clip_seconds: float = 1.0,
    max_clip_seconds: float = 15.0,
):
    """Convert EPIC-KITCHENS-100 dataset to LeRobot format.

    Args:
        data_dir: Root dataset directory (e.g., HF cache snapshot directory)
        repo_id: Repository identifier (e.g., user/epic_kitchens_lerobot)
        push_to_hub: Whether to upload to HuggingFace Hub
        split: Which split to convert ("train" or "validation")
        max_episodes: Maximum number of episodes to convert
        num_shards: Number of shards for distributed processing
        shard_index: Index of this shard (0 to num_shards-1)
        min_clip_seconds: Minimum clip duration in seconds
        max_clip_seconds: Maximum clip duration in seconds
    """
    # Validate paths
    annotations_dir = data_dir
    if not (annotations_dir / f"EPIC_100_{split}.csv").exists():
        # Try alternative path (HuggingFace dataset structure)
        annotations_dir = data_dir / "annotations"
        if not (annotations_dir / f"EPIC_100_{split}.csv").exists():
            raise FileNotFoundError(
                f"Could not find EPIC_100_{split}.csv in {data_dir} or {data_dir}/annotations"
            )

    # Load annotations
    segments = load_annotations(annotations_dir, split)

    # Filter by duration
    min_frames = int(min_clip_seconds * EPIC_FPS)
    max_frames = int(max_clip_seconds * EPIC_FPS)
    segments = [s for s in segments if min_frames <= (s.stop_frame - s.start_frame) <= max_frames]
    logging.info(f"Filtered to {len(segments)} segments with duration {min_clip_seconds}-{max_clip_seconds}s")

    # Apply sharding if specified
    if num_shards is not None and shard_index is not None:
        if shard_index >= num_shards:
            raise ValueError(f"Shard index {shard_index} >= num_shards {num_shards}")
        segments = sorted(segments, key=lambda s: s.narration_id)
        segments = segments[shard_index::num_shards]
        logging.info(f"Shard {shard_index}/{num_shards}: processing {len(segments)} segments")

    # Apply max_episodes limit
    if max_episodes is not None:
        segments = segments[:max_episodes]
        logging.info(f"Limited to {len(segments)} segments")

    # Create LeRobot dataset
    features = get_features()
    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=EPIC_ROBOT_TYPE,
        fps=TARGET_FPS,
        features=features,
    )

    # Process segments
    start_time = time.time()
    episode_count = 0
    skipped_count = 0
    video_cache = {}  # Cache video paths

    for segment in tqdm(segments, desc="Converting episodes"):
        # Find video file
        if segment.video_id not in video_cache:
            video_path = find_video_path(data_dir, segment.video_id, split)
            video_cache[segment.video_id] = video_path

        video_path = video_cache[segment.video_id]
        if video_path is None:
            skipped_count += 1
            continue

        # Extract frames
        frames = extract_clip_frames(
            video_path=video_path,
            start_frame=segment.start_frame,
            stop_frame=segment.stop_frame,
            target_height=EPIC_IMAGE_HEIGHT,
            target_width=EPIC_IMAGE_WIDTH,
            target_fps=TARGET_FPS,
        )

        if frames is None or len(frames) < MIN_CLIP_FRAMES:
            skipped_count += 1
            continue

        # Add frames to dataset
        task_description = f"{segment.verb} {segment.noun}: {segment.narration}"
        for frame in frames:
            lerobot_dataset.add_frame({
                "observation.images.image": frame,
                "task": task_description,
            })

        lerobot_dataset.save_episode()
        episode_count += 1

    # Finalize
    logging.info("Finalizing dataset...")
    lerobot_dataset.finalize()

    elapsed = time.time() - start_time
    logging.info(f"Conversion complete!")
    logging.info(f"  Total episodes: {episode_count}")
    logging.info(f"  Skipped: {skipped_count}")
    logging.info(f"  Time elapsed: {elapsed:.1f}s")
    logging.info(f"  Speed: {episode_count / elapsed:.2f} episodes/s")

    # Validate
    logging.info("Validating dataset...")
    validate_dataset(repo_id)
    logging.info("Dataset validation complete.")

    if push_to_hub:
        logging.info("Pushing to HuggingFace Hub...")
        lerobot_dataset.push_to_hub(
            tags=["epic-kitchens", "epic-kitchens-100", "egocentric", "kitchen"],
            private=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Convert EPIC-KITCHENS-100 to LeRobot format")
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Directory containing annotations and videos subdirectory",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Repository identifier (e.g., user/epic_kitchens_lerobot)",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Upload to HuggingFace Hub after conversion",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation"],
        help="Which split to convert (default: train)",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to convert (for testing)",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards for distributed processing",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=None,
        help="Index of this shard (0 to num_shards-1)",
    )
    parser.add_argument(
        "--min_clip_seconds",
        type=float,
        default=1.0,
        help="Minimum clip duration in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--max_clip_seconds",
        type=float,
        default=15.0,
        help="Maximum clip duration in seconds (default: 15.0)",
    )

    args = parser.parse_args()

    port_epic_kitchens(
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        push_to_hub=args.push_to_hub,
        split=args.split,
        max_episodes=args.max_episodes,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        min_clip_seconds=args.min_clip_seconds,
        max_clip_seconds=args.max_clip_seconds,
    )


if __name__ == "__main__":
    main()