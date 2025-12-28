import requests
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def download_dataset(repo_id: str) -> bool:
    """Download a LeRobot dataset from HuggingFace.

    Args:
        repo_id: The HuggingFace repo ID of the LeRobot dataset.
    """
    print(f"Downloading dataset: {repo_id}")
    try:
        LeRobotDataset(repo_id)
        return True
    except requests.exceptions.HTTPError as e:
        print(f"Error downloading dataset: {e}")
        print("Waiting for 5 minutes before retrying...")
        import time
        time.sleep(300)
        return download_dataset(repo_id)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download a LeRobot dataset from HuggingFace."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="HuggingFace repo ID of the LeRobot dataset",
    )

    args = parser.parse_args()

    success = download_dataset(repo_id=args.repo_id)
    if success:
        print("Dataset downloaded successfully.")
    else:
        print("Failed to download dataset.")
