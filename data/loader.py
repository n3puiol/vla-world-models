# import logging
# from dataclasses import dataclass
# from typing import Dict, Iterator, List

# from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
# import torch
# import torch.nn.functional as F
# from lerobot.datasets.lerobot_dataset import LeRobotDataset
# from lerobot.datasets.transforms import ImageTransformsConfig, ImageTransforms

# from .utils import LeRobotDataConfig, Observation, NormStats

# logger = logging.getLogger(__name__)


# @dataclass
# class DataLoaderConfig:
#     batch_size: int = 8
#     num_workers: int = 4
#     shuffle: bool = True
#     pin_memory: bool = True
#     drop_last: bool = True
#     persistent_workers: bool = True  # Keep workers alive between epochs
#     prefetch_factor: int = 4  # Prefetch more batches per worker


# class LeRobotTransformed(torch.utils.data.IterableDataset):
#     def __init__(self, dataset: LeRobotDataset, data_config: LeRobotDataConfig, norm_stats: NormStats | None):
#         self.dataset = dataset
#         self.data_config = data_config
#         self.norm_stats = norm_stats

#     def __iter__(self) -> Iterator:
#         iterator = iter(self.dataset)
#         while True:
#             try:
#                 item = next(iterator)
#             except StopIteration:
#                 break
#             except Exception as e:
#                 logger.warning(f"Error fetching item from dataset {self.data_config.repo_id}: {e}. Skipping.")
#                 continue
#             try:
#                 yield Observation.from_dict(item, self.data_config.obs, self.norm_stats)
#             except Exception as e:
#                 logger.warning(f"Error processing item in dataset {self.data_config.repo_id}: {e}. Skipping.")


# def create_lerobot_dataset(data_config: LeRobotDataConfig, horizon: int, horizon_skip: int) -> torch.utils.data.IterableDataset:
#     transforms_config = ImageTransformsConfig(
#         enable=True,
#         max_num_transforms=3,
#         random_order=True,
#     )
#     image_transforms = ImageTransforms(transforms_config)

#     dataset_meta = LeRobotDatasetMetadata(
#         data_config.repo_id,
#     )

#     delta_timestamps = {
#         data_config.image_key: [
#             t / dataset_meta.fps for t in range(-horizon, horizon, horizon_skip)
#         ],
#     }
#     # Secondary image keys: current frame only (conditioning, not predicted)
#     for sec_key in data_config.secondary_image_keys:
#         delta_timestamps[sec_key] = [0.0]
#     if data_config.action_key in dataset_meta.features:
#         delta_timestamps[data_config.action_key] = [t / dataset_meta.fps for t in range(0, horizon, horizon_skip)]

#     dataset = LeRobotDataset(
#         data_config.repo_id,
#         image_transforms=image_transforms,
#         delta_timestamps=delta_timestamps,
#     )
#     norm_stats = NormStats.from_dataset(dataset, data_config.obs)

#     return LeRobotTransformed(dataset, data_config, norm_stats)


# def observation_collate_fn(batch: List[Observation]) -> Dict[str, torch.Tensor]:
#     """
#     Collate function for batching Observation dataclass instances.

#     Pads actions and states to the max dimension in the batch so that
#     datasets with different action_dim / state_dim can be mixed.

#     Returns a dict with:
#         - 'observation': Dict mapping view names to images [B, T, H, W, C]
#         - 'actions': Action tensor [B, T, max_action_dim]
#         - 'state': State tensor [B, max_state_dim]
#         - 'action_mask': Bool tensor [B, T, max_action_dim] (True=real)
#         - 'state_mask': Bool tensor [B, max_state_dim] (True=real)
#     """
#     images = torch.stack([obs.image for obs in batch], dim=0)  # [B, T, H, W, C]

#     actions, state = None, None
#     action_mask, state_mask = None, None

#     # Check if ANY sample has actions/state (handles mixed ConcatDataset batches)
#     has_actions = any(obs.action is not None for obs in batch)
#     has_state = any(obs.state is not None for obs in batch)

#     if has_actions:
#         max_action_dim = max(obs.action.shape[-1] for obs in batch if obs.action is not None)
#         T = next(obs.action.shape[0] for obs in batch if obs.action is not None)
#         padded_actions = []
#         padded_action_masks = []
#         for obs in batch:
#             if obs.action is not None:
#                 a = obs.action  # [T, a_i]
#                 am = obs.action_mask  # always set alongside action
#                 assert am is not None
#                 pad_size = max_action_dim - a.shape[-1]
#                 if pad_size > 0:
#                     a = F.pad(a, (0, pad_size), value=0.0)
#                     m = F.pad(am, (0, pad_size), value=False)
#                 else:
#                     m = am
#             else:
#                 a = torch.zeros(T, max_action_dim)
#                 m = torch.zeros(T, max_action_dim, dtype=torch.bool)
#             padded_actions.append(a)
#             padded_action_masks.append(m)
#         actions = torch.stack(padded_actions, dim=0)
#         action_mask = torch.stack(padded_action_masks, dim=0)

#     if has_state:
#         max_state_dim = max(obs.state.shape[-1] for obs in batch if obs.state is not None)
#         padded_states = []
#         padded_state_masks = []
#         for obs in batch:
#             if obs.state is not None:
#                 s = obs.state  # [s_i]
#                 sm = obs.state_mask  # always set alongside state
#                 assert sm is not None
#                 pad_size = max_state_dim - s.shape[-1]
#                 if pad_size > 0:
#                     s = F.pad(s, (0, pad_size), value=0.0)
#                     m = F.pad(sm, (0, pad_size), value=False)
#                 else:
#                     m = sm
#             else:
#                 s = torch.zeros(max_state_dim)
#                 m = torch.zeros(max_state_dim, dtype=torch.bool)
#             padded_states.append(s)
#             padded_state_masks.append(m)
#         state = torch.stack(padded_states, dim=0)
#         state_mask = torch.stack(padded_state_masks, dim=0)

#     # Collate secondary images
#     secondary_images = None
#     has_secondary = any(obs.secondary_images is not None for obs in batch)
#     if has_secondary:
#         all_sec_keys = set()
#         for obs in batch:
#             if obs.secondary_images is not None:
#                 all_sec_keys.update(obs.secondary_images.keys())

#         secondary_images = {}
#         for sec_key in sorted(all_sec_keys):
#             sec_list = []
#             ref = next(
#                 o.secondary_images[sec_key]
#                 for o in batch
#                 if o.secondary_images is not None and sec_key in o.secondary_images
#             )
#             for obs in batch:
#                 if obs.secondary_images is not None and sec_key in obs.secondary_images:
#                     sec_list.append(obs.secondary_images[sec_key])
#                 else:
#                     sec_list.append(torch.zeros_like(ref))
#             secondary_images[sec_key] = torch.stack(sec_list, dim=0)

#     return {
#         "observation": {
#             "image": images,
#         },
#         "secondary_images": secondary_images,
#         "actions": actions,
#         "state": state,
#         "action_mask": action_mask,
#         "state_mask": state_mask,
#     }


# def create_data_loader(
#         data_configs: list[LeRobotDataConfig],
#         loader_config: DataLoaderConfig,
#         horizon: int,
#         horizon_skip: int,
#         egocentric_buffer_size: int = 50,
# ) -> torch.utils.data.DataLoader:
#     """
#     Create a DataLoader for the LeRobot dataset.

#     Args:
#         data_configs: List of configurations for the datasets
#         loader_config: Configuration for the DataLoader
#         horizon: Number of timesteps in horizon
#         horizon_skip: Number of timesteps to skip in horizon
#         egocentric_buffer_size: Number of episodes to buffer for streaming egocentric datasets

#     Returns:
#         DataLoader ready for training
#     """
#     from .egocentric import create_egocentric_dataset

#     datasets = []
#     for data_config in data_configs:
#         if getattr(data_config, "streaming", False):
#             datasets.append(create_egocentric_dataset(data_config, horizon, horizon_skip, egocentric_buffer_size))
#         else:
#             datasets.append(create_lerobot_dataset(data_config, horizon, horizon_skip))

#     dataset = torch.utils.data.ChainDataset(datasets)

#     # persistent_workers and prefetch_factor require num_workers > 0
#     use_persistent = loader_config.persistent_workers and loader_config.num_workers > 0
#     prefetch = loader_config.prefetch_factor if loader_config.num_workers > 0 else None

#     return torch.utils.data.DataLoader(
#         dataset,
#         batch_size=loader_config.batch_size,
#         # Shuffle is handled internally by LeRobotDataset for IterableDatasets
#         shuffle=True,
#         num_workers=loader_config.num_workers,
#         pin_memory=loader_config.pin_memory,
#         drop_last=loader_config.drop_last,
#         collate_fn=observation_collate_fn,
#         persistent_workers=use_persistent,
#         prefetch_factor=prefetch,
#     )
import logging
import random
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.datasets.transforms import ImageTransformsConfig, ImageTransforms

from .utils import LeRobotDataConfig, Observation, NormStats

logger = logging.getLogger(__name__)


@dataclass
class DataLoaderConfig:
    batch_size: int = 8
    num_workers: int = 4
    shuffle: bool = True
    pin_memory: bool = True
    drop_last: bool = True
    persistent_workers: bool = True  # Keep workers alive between epochs
    prefetch_factor: int = 4  # Prefetch more batches per worker


class LeRobotTransformed(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset: LeRobotDataset,
        data_config: LeRobotDataConfig,
        norm_stats: NormStats | None,
    ):
        self.dataset = dataset
        self.data_config = data_config
        self.norm_stats = norm_stats

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Observation:
        for _ in range(10):
            try:
                return Observation.from_dict(
                    self.dataset[index], self.data_config.obs, self.norm_stats
                )
            except Exception as e:
                logger.warning(
                    f"Error processing index {index} in dataset {self.data_config.repo_id}: {e}. Retrying with a random index."
                )
                index = random.randint(0, len(self) - 1)
        raise RuntimeError(
            f"Failed to load a valid sample after 10 retries in dataset {self.data_config.repo_id}."
        )


def create_lerobot_dataset(
    data_config: LeRobotDataConfig,
    horizon: int,
    horizon_skip: int,
    video_backend: str | None = None,
) -> torch.utils.data.Dataset:
    dataset_meta = LeRobotDatasetMetadata(data_config.repo_id)
    transforms_config = ImageTransformsConfig(
        enable=True,
        max_num_transforms=3,
        random_order=True,
    )
    image_transforms = ImageTransforms(transforms_config)

    delta_timestamps = {
        data_config.image_key: [
            t / dataset_meta.fps for t in range(-horizon, horizon, horizon_skip)
        ],
    }
    # Secondary image keys: history only (conditioning, not predicted)
    for sec_key in data_config.secondary_image_keys:
        delta_timestamps[sec_key] = [
            t / dataset_meta.fps for t in range(-horizon, 0, horizon_skip)
        ]
    if data_config.action_key in dataset_meta.features:
        delta_timestamps[data_config.action_key] = [
            t / dataset_meta.fps for t in range(0, horizon, horizon_skip)
        ]

    dataset_kwargs = {}
    if video_backend is not None:
        dataset_kwargs["video_backend"] = video_backend
    dataset = LeRobotDataset(
        data_config.repo_id,
        image_transforms=image_transforms,
        delta_timestamps=delta_timestamps,
        **dataset_kwargs,
    )
    norm_stats = NormStats.from_dataset(dataset, data_config.obs)

    return LeRobotTransformed(dataset, data_config, norm_stats)


def observation_collate_fn(batch: List[Observation]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching Observation dataclass instances.

    Pads actions and states to the max dimension in the batch so that
    datasets with different action_dim / state_dim can be mixed.

    Returns a dict with:
        - 'observation': Dict mapping view names to images [B, T, H, W, C]
        - 'actions': Action tensor [B, T, max_action_dim]
        - 'state': State tensor [B, max_state_dim]
        - 'action_mask': Bool tensor [B, T, max_action_dim] (True=real)
        - 'state_mask': Bool tensor [B, max_state_dim] (True=real)
    """
    images = torch.stack([obs.image for obs in batch], dim=0)  # [B, T, H, W, C]

    actions, state = None, None
    action_mask, state_mask = None, None

    # Check if ANY sample has actions/state (handles mixed ConcatDataset batches)
    has_actions = any(obs.action is not None for obs in batch)
    has_state = any(obs.state is not None for obs in batch)

    if has_actions:
        max_action_dim = max(
            obs.action.shape[-1] for obs in batch if obs.action is not None
        )
        T = next(obs.action.shape[0] for obs in batch if obs.action is not None)
        padded_actions = []
        padded_action_masks = []
        for obs in batch:
            if obs.action is not None:
                a = obs.action  # [T, a_i]
                am = obs.action_mask  # always set alongside action
                assert am is not None
                pad_size = max_action_dim - a.shape[-1]
                if pad_size > 0:
                    a = F.pad(a, (0, pad_size), value=0.0)
                    m = F.pad(am, (0, pad_size), value=False)
                else:
                    m = am
            else:
                a = torch.zeros(T, max_action_dim)
                m = torch.zeros(T, max_action_dim, dtype=torch.bool)
            padded_actions.append(a)
            padded_action_masks.append(m)
        actions = torch.stack(padded_actions, dim=0)
        action_mask = torch.stack(padded_action_masks, dim=0)

    if has_state:
        max_state_dim = max(
            obs.state.shape[-1] for obs in batch if obs.state is not None
        )
        padded_states = []
        padded_state_masks = []
        for obs in batch:
            if obs.state is not None:
                s = obs.state  # [s_i]
                sm = obs.state_mask  # always set alongside state
                assert sm is not None
                pad_size = max_state_dim - s.shape[-1]
                if pad_size > 0:
                    s = F.pad(s, (0, pad_size), value=0.0)
                    m = F.pad(sm, (0, pad_size), value=False)
                else:
                    m = sm
            else:
                s = torch.zeros(max_state_dim)
                m = torch.zeros(max_state_dim, dtype=torch.bool)
            padded_states.append(s)
            padded_state_masks.append(m)
        state = torch.stack(padded_states, dim=0)
        state_mask = torch.stack(padded_state_masks, dim=0)

    # Collate secondary images
    secondary_images = None
    has_secondary = any(obs.secondary_images is not None for obs in batch)
    if has_secondary:
        all_sec_keys = set()
        for obs in batch:
            if obs.secondary_images is not None:
                all_sec_keys.update(obs.secondary_images.keys())

        secondary_images = {}
        for sec_key in sorted(all_sec_keys):
            sec_list = []
            ref = next(
                o.secondary_images[sec_key]
                for o in batch
                if o.secondary_images is not None and sec_key in o.secondary_images
            )
            for obs in batch:
                if obs.secondary_images is not None and sec_key in obs.secondary_images:
                    sec_list.append(obs.secondary_images[sec_key])
                else:
                    sec_list.append(torch.zeros_like(ref))
            secondary_images[sec_key] = torch.stack(sec_list, dim=0)

    return {
        "observation": {
            "image": images,
        },
        "secondary_images": secondary_images,
        "actions": actions,
        "state": state,
        "action_mask": action_mask,
        "state_mask": state_mask,
    }


def create_data_loader(
    data_configs: list[LeRobotDataConfig],
    loader_config: DataLoaderConfig,
    horizon: int,
    horizon_skip: int,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the LeRobot dataset.

    Args:
        data_configs: List of configurations for the datasets
        loader_config: Configuration for the DataLoader
        horizon: Number of timesteps in horizon
        horizon_skip: Number of timesteps to skip in horizon

    Returns:
        DataLoader ready for training
    """
    datasets = []
    for data_config in data_configs:
        datasets.append(create_lerobot_dataset(data_config, horizon, horizon_skip))

    dataset = torch.utils.data.ConcatDataset(datasets)

    # persistent_workers and prefetch_factor require num_workers > 0
    use_persistent = loader_config.persistent_workers and loader_config.num_workers > 0
    prefetch = loader_config.prefetch_factor if loader_config.num_workers > 0 else None

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=loader_config.batch_size,
        shuffle=loader_config.shuffle,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        drop_last=loader_config.drop_last,
        collate_fn=observation_collate_fn,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch,
    )
