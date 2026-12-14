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
    secondary_images: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class LeRobotDataConfig:
    repo_id: str
    sequence_keys: list[str]
    image_key: str
    action_key: str
    state_key: str
    task_key: str
    secondary_image_keys: list[str] = dataclasses.field(default_factory=list)
    streaming: bool = False  # If True, stream from HF hub instead of loading from disk

    @property
    def obs(self) -> ObservationMapping:
        return ObservationMapping(
            image=self.image_key, action=self.action_key,
            state=self.state_key, task=self.task_key,
            secondary_images=self.secondary_image_keys,
        )


@dataclasses.dataclass
class NormStat:
    mean: np.ndarray
    std: np.ndarray
    min: np.ndarray
    max: np.ndarray
    _tensor_cache: dict = dataclasses.field(default_factory=dict, repr=False)

    def get_tensors(self, dim: int, dtype: torch.dtype, device: torch.device) -> dict:
        """Get cached tensors for normalization, creating if needed."""
        cache_key = (dim, dtype, device)
        if cache_key not in self._tensor_cache:
            self._tensor_cache[cache_key] = {
                "mean": torch.tensor(self.mean[:dim], dtype=dtype, device=device),
                "std": torch.tensor(self.std[:dim], dtype=dtype, device=device),
                "min": torch.tensor(self.min[:dim], dtype=dtype, device=device),
                "max": torch.tensor(self.max[:dim], dtype=dtype, device=device),
            }
        return self._tensor_cache[cache_key]
 

@dataclasses.dataclass
class NormStats:
    state: NormStat | None = None
    actions: NormStat | None = None

    @classmethod
    def from_dataset(
        cls, dataset, mapping: ObservationMapping, override: dict | None = None
    ) -> "NormStats | None":
        """Create NormStats from LeRobotDataset metadata statistics.

        Only includes stats for features that exist in the dataset.
        Returns None if neither state nor action stats are available.

        override: {"action"|"state": {"min": [...], "max": [...]}} replaces the
        dataset's min/max (review 1.7). Observation._normalize composes to plain
        min-max scaling, so min/max alone define the mapping; mean/std are kept
        from the dataset only for completeness.
        """
        stats = {k: dict(v) for k, v in dataset.meta.stats.items()}
        for kind, key in (("action", mapping.action), ("state", mapping.state)):
            if override and override.get(kind) and key in stats:
                for bound in ("min", "max"):
                    if bound in override[kind]:
                        stats[key][bound] = np.asarray(override[kind][bound], dtype=np.float64)
        state_stat = None
        if mapping.state in stats:
            state_stat = NormStat(
                mean=np.array(stats[mapping.state]["mean"]),
                std=np.array(stats[mapping.state]["std"]),
                min=np.array(stats[mapping.state]["min"]),
                max=np.array(stats[mapping.state]["max"]),
            )
        action_stat = None
        if mapping.action in stats:
            action_stat = NormStat(
                mean=np.array(stats[mapping.action]["mean"]),
                std=np.array(stats[mapping.action]["std"]),
                min=np.array(stats[mapping.action]["min"]),
                max=np.array(stats[mapping.action]["max"]),
            )
        if state_stat is None and action_stat is None:
            return None
        return cls(state=state_stat, actions=action_stat)


def norm_stat_to_dict(stat: NormStat | None) -> dict | None:
    """JSON/torch.save-friendly form of a NormStat (stored in checkpoints)."""
    if stat is None:
        return None
    return {k: np.asarray(getattr(stat, k), dtype=np.float64).flatten().tolist()
            for k in ("mean", "std", "min", "max")}


@dataclasses.dataclass
class Observation:
    image: torch.Tensor  # [t, h, w, c], float32, [-1, 1], 224x224 (batched: [b, t, h, w, c])
    action: torch.Tensor | None  # [t, a], normalized (batched: [b, t, a])
    state: torch.Tensor | None  # [s], normalized (batched: [b, s])
    task: str
    action_mask: torch.Tensor | None = None  # [t, a], bool, True=real (batched: [b, t, a])
    state_mask: torch.Tensor | None = None  # [s], bool, True=real (batched: [b, s])
    secondary_images: dict[str, torch.Tensor] | None = None  # {view: [t_hist, h, w, c]}
    future_is_pad: torch.Tensor | None = None  # [t_future], bool, True = padded (out of episode)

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
        """Normalize to [-1, 1] via z-score then min-max rescaling.

        1. Z-score: (x - mean) / std  — centers and scales by distribution
        2. Min-max on z-scored bounds: maps the observed z-range to [-1, 1]
        3. Clamp: ensures [-1, 1] for any out-of-distribution values
        """
        dim = x.shape[-1]
        tensors = stats.get_tensors(dim, x.dtype, x.device)
        mean, std = tensors["mean"], tensors["std"]
        min_val, max_val = tensors["min"], tensors["max"]

        # Z-score normalize
        std_safe = std.clamp(min=1e-6)
        x = (x - mean) / std_safe

        # Compute z-scored min/max bounds per dimension
        z_min = (min_val - mean) / std_safe
        z_max = (max_val - mean) / std_safe
        z_span = (z_max - z_min).clamp(min=1e-6)

        # Rescale z-scored values to [-1, 1] using the observed z-range
        x = 2.0 * (x - z_min) / z_span - 1.0
        return x.clamp(-1.0, 1.0)

    @classmethod
    def from_dict(
        cls,
        data: dict,
        mapping: ObservationMapping,
        norm_stats: NormStats | None,
        num_future: int | None = None,
    ) -> "Observation":
        # Process images: float32, [-1, 1], 224x224, [t, h, w, c] (batch added by DataLoader)
        image = cls._process_image(data[mapping.image])

        action, state = None, None
        action_mask, state_mask = None, None

        if mapping.action in data and norm_stats is not None and norm_stats.actions is not None:
            action = data[mapping.action].to(torch.float32)
            action = cls._normalize(action, norm_stats.actions)
            action_mask = torch.ones(action.shape, dtype=torch.bool)

        if mapping.state in data and norm_stats is not None and norm_stats.state is not None:
            state = data[mapping.state].to(torch.float32)
            state = cls._normalize(state, norm_stats.state)
            state_mask = torch.ones(state.shape, dtype=torch.bool)

        # Process secondary camera views (history only)
        secondary_images = None
        if mapping.secondary_images:
            sec = {}
            for sec_key in mapping.secondary_images:
                if sec_key in data:
                    sec[sec_key] = cls._process_image(data[sec_key])
            if sec:
                secondary_images = sec

        # LeRobot clamps out-of-episode indices and flags them in <key>_is_pad;
        # keep the flags of the predicted frames so the loss can mask them
        future_is_pad = None
        pad_key = f"{mapping.image}_is_pad"
        if num_future and pad_key in data:
            future_is_pad = torch.as_tensor(data[pad_key], dtype=torch.bool)[-num_future:]

        return cls(
            image=image,
            action=action,
            state=state,
            task=data[mapping.task],
            action_mask=action_mask,
            state_mask=state_mask,
            secondary_images=secondary_images,
            future_is_pad=future_is_pad,
        )
