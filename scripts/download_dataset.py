import requests
import time
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def download_dataset(repo_id: str, revision: str = None) -> bool:
    """Download a LeRobot dataset from HuggingFace.

    Args:
        repo_id: The HuggingFace repo ID of the LeRobot dataset.
        revision: Optional git revision (branch, tag, or commit hash).
    """
    print(f"Downloading dataset: {repo_id}" + (f" (revision: {revision})" if revision else ""))
    try:
        LeRobotDataset(repo_id, revision=revision)
        return True
    except requests.exceptions.HTTPError as e:
        print(f"Error downloading dataset: {e}")
        print("Waiting for 5 minutes before retrying...")
        time.sleep(300)
        return download_dataset(repo_id, revision=revision)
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
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional git revision (branch, tag, or commit hash)",
    )

    args = parser.parse_args()

    success = download_dataset(repo_id=args.repo_id, revision=args.revision)
    if success:
        print("Dataset downloaded successfully.")
    else:
        print("Failed to download dataset.")
