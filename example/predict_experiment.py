import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForImageTextToText

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from models.ac_predictor import vit_ac_predictor
from utils import encode_dataset, make_prediction, load_checkpoint


def run_prediction(predictor, episode, policy, device, batch_size):
    """Run prediction on an episode and calculate metrics"""
    predictor.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        last_pred = None
        for encoded, action, state in encode_dataset(episode, policy, device, batch_size=batch_size):
            pred, target_encoded, last_pred = make_prediction(predictor, encoded, action, state, last_pred)

            # Store predictions and targets for metrics calculation
            all_preds.append(pred.cpu())
            all_targets.append(target_encoded.cpu())

    # Concatenate all predictions and targets
    if all_preds:
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        # Calculate metrics
        l1_loss = torch.nn.functional.l1_loss(all_preds, all_targets).item()
        l2_loss = torch.nn.functional.mse_loss(all_preds, all_targets).item()

        return {
            'l1_loss': l1_loss,
            'l2_loss': l2_loss,
            'predictions': all_preds,
            'targets': all_targets
        }
    else:
        return None


def main():
    args = parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    dataset = LeRobotDataset(args.dataset_path)
    action_dim = dataset.features['action']['shape'][0]
    print(f"Action dimension from dataset: {action_dim}")

    # Initialize model with same architecture as training
    predictor = vit_ac_predictor(
        img_size=(args.img_height, args.img_width),
        depth=args.predictor_depth,
        action_embed_dim=action_dim,
        predictor_embed_dim=args.embed_dim,
        patch_size=args.patch_size,
        num_frames=args.num_frames
    ).to(device)

    # Load policy model
    policy = SmolVLAPolicy.from_pretrained(args.policy_model).to(device)
    # policy.model.vlm_with_expert.vlm = AutoModelForImageTextToText.from_pretrained(
    #     "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    #     torch_dtype=torch.float,
    # ).to(device)
    policy.eval()

    # Load saved model weights
    epoch, loss = load_checkpoint(predictor, args.model_path)
    print(f"Loaded model from epoch {epoch} with validation loss {loss:.4f}")

    # Get episodes to test on
    all_episodes = [LeRobotDataset(args.dataset_path, episodes=[i]) for i in range(dataset.num_episodes)]
    train_split = int(len(all_episodes) * (1 - args.test_split))
    test_episodes = all_episodes[train_split:]
    print(f"Testing on {len(test_episodes)} episodes")

    # Run prediction on specified episode or all test episodes
    results = []
    if args.episode_idx is not None:
        if args.episode_idx >= train_split:
            episode_idx = args.episode_idx - train_split  # Convert to index in test_episodes
            episode = test_episodes[episode_idx]
            print(f"Running prediction on episode {args.episode_idx}")
            result = run_prediction(predictor, episode, policy, device, args.batch_size)
            if result:
                results.append((args.episode_idx, result))
        else:
            print(f"Warning: Episode {args.episode_idx} is in the training set. Using it anyway.")
            episode = LeRobotDataset(args.dataset_path, episodes=[args.episode_idx])
            result = run_prediction(predictor, episode, policy, device, args.batch_size)
            if result:
                results.append((args.episode_idx, result))
    else:
        for i, episode in enumerate(tqdm(test_episodes, desc="Running predictions")):
            result = run_prediction(predictor, episode, policy, device, args.batch_size)
            if result:
                results.append((i + train_split, result))

    # Calculate and print average metrics
    if results:
        avg_l1_loss = np.mean([r[1]['l1_loss'] for r in results])
        avg_l2_loss = np.mean([r[1]['l2_loss'] for r in results])
        print(f"Average L1 Loss: {avg_l1_loss:.4f}")
        print(f"Average L2 Loss (MSE): {avg_l2_loss:.4f}")

        # Save results if requested
        if args.save_predictions:
            os.makedirs(args.output_dir, exist_ok=True)
            for episode_idx, result in results:
                save_path = os.path.join(args.output_dir, f"episode_{episode_idx}_predictions.pt")
                torch.save({
                    'episode_idx': episode_idx,
                    'l1_loss': result['l1_loss'],
                    'l2_loss': result['l2_loss'],
                    'predictions': result['predictions'],
                    'targets': result['targets']
                }, save_path)
            print(f"Saved prediction results to {args.output_dir}")
    else:
        print("No valid prediction results obtained.")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Run prediction experiment with trained model")

    # Model loading parameters
    parser.add_argument("--model_path", type=str,
                        default="outputs/train/predictor_20250704_175805/predictor_best.pt",
                        help="Path to the trained predictor model")

    # Dataset parameters
    parser.add_argument("--dataset_path", type=str, default="lerobot/svla_so101_pickplace",
                        help="Path to the dataset")
    parser.add_argument("--episode_idx", type=int, default=None,
                        help="Specific episode to run prediction on (None for all test episodes)")
    parser.add_argument("--test_split", type=float, default=0.2,
                        help="Proportion of episodes to use as test set")

    # Model parameters (should match the trained model)
    parser.add_argument("--policy_model", type=str, default="lerobot/smolvla_base",
                        help="Name or path of the policy model")
    parser.add_argument("--img_height", type=int, default=512,
                        help="Image height for the predictor model")
    parser.add_argument("--img_width", type=int, default=512,
                        help="Image width for the predictor model")
    parser.add_argument("--predictor_depth", type=int, default=8,
                        help="Depth of the predictor model")
    parser.add_argument("--embed_dim", type=int, default=768,
                        help="Dimension of the predictor embeddings")
    parser.add_argument("--patch_size", type=int, default=16,
                        help="Patch size for vision model")
    parser.add_argument("--num_frames", type=int, default=64,
                        help="Number of frames to predict")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for inference")

    # Output parameters
    parser.add_argument("--save_predictions", action="store_true",
                        help="Whether to save predictions to a file")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions",
                        help="Directory to save prediction results")

    # Visualization parameters
    parser.add_argument("--visualize", action="store_true",
                        help="Visualize predictions (not implemented yet)")

    return parser.parse_args()


if __name__ == "__main__":
    main()
