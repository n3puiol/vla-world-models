import dataclasses
import json
import pathlib
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


class RunningStats:
    """Compute running statistics of a batch of vectors."""

    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None

    def update(self, batch: np.ndarray) -> None:
        """Update the running statistics with a batch of vectors.

        Args:
            batch: A 2D array where each row is a new vector.
        """
        if batch.ndim == 1:
            batch = batch.reshape(-1, 1)
        num_elements, vector_length = batch.shape

        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
        else:
            if vector_length != self._mean.size:
                raise ValueError("The length of new vectors does not match the initialized vector length.")

        self._count += num_elements

        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        # Update running mean and mean of squares
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)

    def get_statistics(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute and return the mean and std of the vectors processed so far.

        Returns:
            Tuple of (mean, std) arrays.
        """
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        return self._mean, stddev


@dataclasses.dataclass
class NormStat:
    mean: np.ndarray
    std: np.ndarray


@dataclasses.dataclass
class NormStats:
    state: NormStat
    actions: NormStat

    @classmethod
    def from_dataset(cls, dataset) -> "NormStats":
        """Create NormStats from LeRobotDataset metadata statistics."""
        stats = dataset.meta.stats
        return cls(
            state=NormStat(
                mean=np.array(stats["observation.state"]["mean"]),
                std=np.array(stats["observation.state"]["std"]),
            ),
            actions=NormStat(
                mean=np.array(stats["action"]["mean"]),
                std=np.array(stats["action"]["std"]),
            )
        )

    @classmethod
    def load(cls, directory: str) -> "NormStats":
        path = pathlib.Path(directory) / "norm_stats.json"
        if not path.exists():
            raise FileNotFoundError(f"Norm stats file not found at: {path}")
        content = json.loads(path.read_text())["norm_stats"]
        return cls(
            state=NormStat(
                mean=np.array(content["state"]["mean"]),
                std=np.array(content["state"]["std"]),
            ),
            actions=NormStat(
                mean=np.array(content["actions"]["mean"]),
                std=np.array(content["actions"]["std"]),
            )
        )


@dataclasses.dataclass
class ObservationMapping:
    image: str = "observation.images.image"
    # wrist_image: str = "observation.images.wrist_image"

    # Fixed mappings (always the same across datasets)
    action: str = dataclasses.field(default="action", init=False)
    state: str = dataclasses.field(default="observation.state", init=False)
    prompt: str = dataclasses.field(default="task", init=False)


@dataclasses.dataclass
class LeRobotDataConfig:
    repo_id: str
    sequence_keys: list[str]
    image_key: str = "observation.images.image"

    @property
    def obs(self) -> ObservationMapping:
        return ObservationMapping(image=self.image_key)


@dataclasses.dataclass
class Observation:
    image: torch.Tensor  # [t, h, w, c], float32, [-1, 1], 224x224 (batched: [b, t, h, w, c])
    # wrist_image: torch.Tensor  # [t, h, w, c], float32, [-1, 1], 224x224 (batched: [b, t, h, w, c])
    action: torch.Tensor  # [t, a], normalized (batched: [b, t, a])
    state: torch.Tensor  # [s], normalized (batched: [b, s])
    prompt: str

    @staticmethod
    def _process_image(image: torch.Tensor) -> torch.Tensor:
        """Process image to float32, [-1, 1], 224x224, shape [t, h, w, c] (batch added by DataLoader)."""
        # Ensure float32
        image = image.to(torch.float32)

        # Input shape is [t, c, h, w] from LeRobot dataset
        # Convert to [t, h, w, c]
        if image.dim() == 4 and image.shape[1] in (1, 3):  # [t, c, h, w]
            image = image.permute(0, 2, 3, 1)  # -> [t, h, w, c]

        t, h, w, c = image.shape

        # Resize to 224x224 if needed
        if h != 224 or w != 224:
            image = image.permute(0, 3, 1, 2)  # [t, c, h, w]
            image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
            image = image.permute(0, 2, 3, 1)  # [t, h, w, c]

        # Scale to [-1, 1] if in [0, 255] or [0, 1]
        if image.max() > 1.0:
            image = image / 255.0
        image = image * 2.0 - 1.0

        return image

    @staticmethod
    def _normalize(x: torch.Tensor, stats: NormStat) -> torch.Tensor:
        """Normalize using (x - mean) / (std + 1e-6)."""
        # Slice stats to match input dimension if needed
        dim = x.shape[-1]
        mean = torch.tensor(stats.mean[:dim], dtype=x.dtype, device=x.device)
        std = torch.tensor(stats.std[:dim], dtype=x.dtype, device=x.device)
        return (x - mean) / (std + 1e-6)

    @classmethod
    def from_dict(cls, data: dict, mapping: ObservationMapping, norm_stats: NormStats) -> "Observation":
        # Process images: float32, [-1, 1], 224x224, [t, h, w, c] (batch added by DataLoader)
        image = cls._process_image(data[mapping.image])
        # wrist_image = cls._process_image(data[mapping.wrist_image])

        # Process actions: [t, a], normalized (batch added by DataLoader)
        action = data[mapping.action].to(torch.float32)
        action = cls._normalize(action, norm_stats.actions)

        # Process state: [s], normalized (batch added by DataLoader)
        state = data[mapping.state].to(torch.float32)
        state = cls._normalize(state, norm_stats.state)

        return cls(
            image=image,
            # wrist_image=wrist_image,
            action=action,
            state=state,
            prompt=data[mapping.prompt]
        )
