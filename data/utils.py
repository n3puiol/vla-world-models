import dataclasses

import numpy as np
import torch
import torch.nn.functional as F


@dataclasses.dataclass
class ObservationMapping:
    image: str
    action: str
    state: str
    task: str


@dataclasses.dataclass
class LeRobotDataConfig:
    repo_id: str
    sequence_keys: list[str]
    image_key: str
    action_key: str
    state_key: str
    task_key: str

    @property
    def obs(self) -> ObservationMapping:
        return ObservationMapping(image=self.image_key, action=self.action_key, state=self.state_key, task=self.task_key)
    
@dataclasses.dataclass
class NormStat:
    mean: np.ndarray
    std: np.ndarray


@dataclasses.dataclass
class NormStats:
    state: NormStat
    actions: NormStat

    @classmethod
    def from_dataset(cls, dataset, mapping: ObservationMapping) -> "NormStats":
        """Create NormStats from LeRobotDataset metadata statistics."""
        stats = dataset.meta.stats
        return cls(
            state=NormStat(
                mean=np.array(stats[mapping.state]["mean"]),
                std=np.array(stats[mapping.state]["std"]),
            ),
            actions=NormStat(
                mean=np.array(stats[mapping.action]["mean"]),
                std=np.array(stats[mapping.action]["std"]),
            )
        )


@dataclasses.dataclass
class Observation:
    image: torch.Tensor  # [t, h, w, c], float32, [-1, 1], 224x224 (batched: [b, t, h, w, c])
    action: torch.Tensor | None  # [t, a], normalized (batched: [b, t, a])
    state: torch.Tensor | None  # [s], normalized (batched: [b, s])
    task: str
    action_mask: torch.Tensor | None = None  # [t, a], bool, True=real (batched: [b, t, a])
    state_mask: torch.Tensor | None = None  # [s], bool, True=real (batched: [b, s])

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
    def from_dict(cls, data: dict, mapping: ObservationMapping, norm_stats: NormStats | None) -> "Observation":
        # Process images: float32, [-1, 1], 224x224, [t, h, w, c] (batch added by DataLoader)
        image = cls._process_image(data[mapping.image])

        action, state = None, None
        action_mask, state_mask = None, None
        if norm_stats is not None:
            # Process actions: [t, a], normalized (batch added by DataLoader)
            action = data[mapping.action].to(torch.float32)
            action = cls._normalize(action, norm_stats.actions)
            action_mask = torch.ones(action.shape, dtype=torch.bool)

            # Process state: [s], normalized (batch added by DataLoader)
            state = data[mapping.state].to(torch.float32)
            state = cls._normalize(state, norm_stats.state)
            state_mask = torch.ones(state.shape, dtype=torch.bool)

        return cls(
            image=image,
            action=action,
            state=state,
            task=data[mapping.task],
            action_mask=action_mask,
            state_mask=state_mask,
        )
