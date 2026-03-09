"""Streaming map-style Dataset for builddotai/Egocentric-100K.

Wraps the HF streaming IterableDataset as a torch map-style Dataset by
maintaining an in-memory buffer of decoded episodes.  Compatible with
``ConcatDataset`` and ``create_data_loader``.

Design
------
- ``_fill_buffer()`` synchronously streams episodes, decodes mp4 bytes to
  frames, and fills a ring buffer.
- Each episode's frames are stored as a contiguous uint8 numpy array.
- A flat index maps sample indices → (episode_buffer_slot, center_frame).
- ``__getitem__`` extracts a temporal window around the center frame and
  returns a dict matching the LeRobotDataset output format so that
  ``Observation.from_dict`` works unchanged.
- At epoch boundaries the buffer can optionally be refreshed with new
  episodes from the stream.
"""

import logging
import random
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.utils.data
from datasets import Features, Value, load_dataset
from torchvision import transforms

logger = logging.getLogger(__name__)

IMAGE_KEY = "observation.images.image"
TARGET_H, TARGET_W = 224, 224


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_mp4_bytes(mp4_bytes: bytes) -> np.ndarray | None:
    """Decode mp4 bytes → uint8 array (N, H, W, 3) RGB, or None on failure."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            tmp.write(mp4_bytes)
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # BGR → RGB, resize + center crop
                frame = _preprocess_frame(frame)
                frames.append(frame)
            cap.release()
        if len(frames) == 0:
            return None
        return np.stack(frames)  # (N, H, W, 3) uint8
    except Exception as e:
        logger.debug(f"Failed to decode mp4: {e}")
        return None


def _preprocess_frame(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max(TARGET_H / h, TARGET_W / w)
    new_h, new_w = int(h * scale), int(w * scale)
    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    sy = (new_h - TARGET_H) // 2
    sx = (new_w - TARGET_W) // 2
    frame = frame[sy : sy + TARGET_H, sx : sx + TARGET_W]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _subsample(frames: np.ndarray, source_fps: float, target_fps: int) -> np.ndarray:
    if source_fps <= target_fps:
        return frames
    step = source_fps / target_fps
    indices = [int(i * step) for i in range(int(len(frames) / step))]
    indices = [i for i in indices if i < len(frames)]
    return frames[indices]


# ---------------------------------------------------------------------------
# Episode buffer entry
# ---------------------------------------------------------------------------

@dataclass
class _Episode:
    frames: np.ndarray  # (N, H, W, 3) uint8
    task: str


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EgocentricStreamingDataset(torch.utils.data.Dataset):
    """Map-style dataset backed by a streaming episode buffer.

    Parameters
    ----------
    buffer_size : int
        Number of episodes to keep in the in-memory ring buffer.
    fps : int
        Target frames-per-second (source clips are subsampled).
    window_size : int
        Number of frames in each sample's temporal window.  This should match
        ``len(delta_timestamps[image_key])`` used by the training pipeline.
    min_episode_frames : int
        Discard episodes with fewer frames after subsampling.
    task : str
        Task string returned with every sample.
    image_transforms : callable | None
        Optional torchvision transform applied per-frame (augmentation).
    """

    def __init__(
        self,
        buffer_size: int = 500,
        fps: int = 10,
        window_size: int = 12,
        min_episode_frames: int = 10,
        task: str = "egocentric manipulation",
        image_transforms=None,
    ):
        super().__init__()
        self.buffer_size = buffer_size
        self.fps = fps
        self.window_size = window_size
        self.min_episode_frames = max(min_episode_frames, window_size)
        self.task = task
        self.image_transforms = image_transforms
        self._to_tensor = transforms.ToTensor()  # HWC uint8 → CHW float32 [0,1]

        # Buffer
        self._episodes: list[_Episode] = []
        self._index: list[tuple[int, int]] = []  # (episode_slot, center_frame)

        # Streaming state
        self._stream_iter = None
        self._stream_exhausted = False
        self._lock = threading.Lock()

        # Start streaming
        self._init_stream()
        self._fill_buffer()

    # ---- stream management ------------------------------------------------

    def _init_stream(self):
        hf_features = Features({
            "mp4": Value("binary"),
            "json": {
                "factory_id": Value("string"),
                "worker_id": Value("string"),
                "clip_number": Value("int64"),
                "duration_sec": Value("float64"),
                "width": Value("int64"),
                "height": Value("int64"),
                "fps": Value("float64"),
                "size_bytes": Value("int64"),
                "codec": Value("string"),
            },
            "__key__": Value("string"),
            "__url__": Value("string"),
        })
        dataset = load_dataset(
            "builddotai/Egocentric-100K",
            streaming=True,
            features=hf_features,
            split="train",
        )
        self._stream_iter = iter(dataset.shuffle(seed=random.randint(0, 2**31), buffer_size=self.buffer_size))

    def _next_episode(self) -> _Episode | None:
        """Pull the next valid episode from the stream."""
        while not self._stream_exhausted:
            try:
                example = next(self._stream_iter)
            except StopIteration:
                self._stream_exhausted = True
                return None

            mp4_bytes = example["mp4"]
            metadata = example["json"]

            frames = _decode_mp4_bytes(mp4_bytes)
            if frames is None:
                continue

            source_fps = metadata.get("fps", 30.0) or 30.0
            frames = _subsample(frames, source_fps, self.fps)

            if len(frames) < self.min_episode_frames:
                continue

            return _Episode(frames=frames, task=self.task)

        return None

    def _fill_buffer(self):
        """Fill the buffer up to ``buffer_size`` episodes from the stream."""
        while len(self._episodes) < self.buffer_size:
            ep = self._next_episode()
            if ep is None:
                break
            self._episodes.append(ep)

        self._rebuild_index()

    def _rebuild_index(self):
        """Build flat index: (episode_slot, center_frame) for all valid windows."""
        half = self.window_size // 2
        index = []
        for ep_idx, ep in enumerate(self._episodes):
            n = len(ep.frames)
            for center in range(half, n - (self.window_size - half)):
                index.append((ep_idx, center))
        self._index = index

    def refresh_buffer(self, num_replace: int | None = None):
        """Replace some episodes with fresh ones from the stream.

        Call this between epochs to get new data.  If the stream is exhausted
        it re-initializes from the beginning (infinite cycling).
        """
        if self._stream_exhausted:
            self._init_stream()

        num_replace = num_replace or max(1, len(self._episodes) // 4)
        replaced = 0
        for _ in range(num_replace):
            ep = self._next_episode()
            if ep is None:
                break
            # Replace a random slot
            slot = random.randint(0, len(self._episodes) - 1)
            self._episodes[slot] = ep
            replaced += 1

        if replaced > 0:
            self._rebuild_index()

    # ---- torch.utils.data.Dataset interface --------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, center = self._index[idx]
        ep = self._episodes[ep_idx]
        half = self.window_size // 2

        start = center - half
        end = start + self.window_size
        window = ep.frames[start:end]  # (T, H, W, 3) uint8

        # Convert to [T, C, H, W] float32 [0, 1]  (matches hf_transform_to_torch)
        frames_t = torch.stack([self._to_tensor(f) for f in window])  # (T, C, H, W)

        # Apply image augmentations if provided
        if self.image_transforms is not None:
            frames_t = torch.stack([self.image_transforms(f) for f in frames_t])

        return {
            IMAGE_KEY: frames_t,  # [T, C, H, W] float32
            "task": ep.task,
        }

    @property
    def meta(self):
        """Minimal meta stub so NormStats.from_dataset doesn't crash."""
        return _MetaStub(fps=self.fps)


class _MetaStub:
    """Mimics the subset of LeRobotDatasetMetadata needed by the loader."""

    def __init__(self, fps: int):
        self.fps = fps
        self.stats = {}
        self.video_keys = []
        self.camera_keys = [IMAGE_KEY]
        self.image_keys = []
        self.features = {
            IMAGE_KEY: {
                "dtype": "video",
                "shape": (TARGET_H, TARGET_W, 3),
                "names": ["height", "width", "channels"],
            },
        }


# ---------------------------------------------------------------------------
# Factory (drop-in alongside create_lerobot_dataset)
# ---------------------------------------------------------------------------

def create_egocentric_dataset(
    data_config,
    horizon: int,
    horizon_skip: int,
    buffer_size: int = 500,
) -> torch.utils.data.Dataset:
    """Create an EgocentricStreamingDataset wrapped in LeRobotTransformed.

    Compatible with ``create_data_loader`` — returns the same type as
    ``create_lerobot_dataset``.
    """
    from data.loader import LeRobotTransformed
    from data.utils import NormStats
    from lerobot.datasets.transforms import ImageTransformsConfig, ImageTransforms

    transforms_config = ImageTransformsConfig(
        enable=True,
        max_num_transforms=3,
        random_order=True,
    )
    image_transforms = ImageTransforms(transforms_config)

    window_size = len(range(-horizon, horizon, horizon_skip))

    dataset = EgocentricStreamingDataset(
        buffer_size=buffer_size,
        fps=10,
        window_size=window_size,
        image_transforms=image_transforms,
    )

    # No actions/state → norm_stats is None
    norm_stats = NormStats.from_dataset(dataset, data_config.obs)

    return LeRobotTransformed(dataset, data_config, norm_stats)
