import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset

from data.utils import LeRobotDataConfig, Observation, NormStats, ObservationMapping


class LeRobotTransformed(torch.utils.data.Dataset):
    def __init__(self, dataset: LeRobotDataset, data_config: LeRobotDataConfig, norm_stats: NormStats):
        self.dataset = dataset
        self.data_config = data_config
        self.norm_stats = norm_stats

    def __getitem__(self, index: int) -> Observation:
        return Observation.from_dict(self.dataset[index], self.data_config.obs, self.norm_stats)


def create_lerobot_dataset(data_config: LeRobotDataConfig, action_horizon: int) -> torch.utils.data.Dataset:
    dataset_meta = LeRobotDatasetMetadata(data_config.repo_id)
    horizon = range(action_horizon)
    dataset = LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in horizon]
            for key in data_config.sequence_keys
        },
    )
    norm_stats = NormStats.load(data_config.norm_stats_dir)

    return LeRobotTransformed(dataset, data_config, norm_stats)

if __name__ == "__main__":
    config = LeRobotDataConfig(
        repo_id="IPEC-COMMUNITY/viola_lerobot",
        sequence_keys=["action", "observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"],
        norm_stats_dir="/Users/louis/real_doc/Masters/Thesis/HALlucinator/assets/IPEC-COMMUNITY/viola_lerobot",
        obs=ObservationMapping(
            image="observation.images.agentview_rgb",
            wrist_image="observation.images.eye_in_hand_rgb",
            prompt="task",
        )
    )

    dataset = create_lerobot_dataset(config, 10)
    print(dataset[0])