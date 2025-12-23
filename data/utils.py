import dataclasses
import json
import pathlib

import numpy as np
import torch

@dataclasses.dataclass
class NormStat:
    mean: np.ndarray
    std: np.ndarray

@dataclasses.dataclass
class NormStats:
    state: NormStat
    actions: NormStat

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
    wrist_image: str = "observation.images.wrist_image"
    action: str = "action"
    state: str = "observation.state"
    prompt: str = "prompt"


@dataclasses.dataclass
class LeRobotDataConfig:
    repo_id: str
    obs: ObservationMapping
    sequence_keys: list[str]
    norm_stats_dir: str


@dataclasses.dataclass
class Observation:
    # TODO: Ensure images are float32, [-1, 1], 224x224, and of shape [b, t, h, w, c]
    # TODO: Ensure actions are shape [b, t, a]
    # TODO: Ensure states are shape [b, s]
    # TODO: Normalize using norm_stats and ignore q01 and q99: (x - stats.mean) / (stats.std + 1e-6)

    image: torch.Tensor
    wrist_image: torch.Tensor
    action: torch.Tensor
    state: torch.Tensor
    prompt: str

    @classmethod
    def from_dict(cls, data: dict, mapping: ObservationMapping, norm_stats: NormStats) -> "Observation":
        return cls(
            image=data[mapping.image],
            wrist_image=data[mapping.wrist_image],
            action=data[mapping.action],
            state=data[mapping.state],
            prompt=data[mapping.prompt]
        )
