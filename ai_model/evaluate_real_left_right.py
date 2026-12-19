
import torch
import numpy as np
from pathlib import Path
from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"
MODEL_PATH = ROOT / "models" / "latent_world_model.pth"

DEVICE = torch.device("cpu")


def main():
    current = torch.tensor(
        np.load(DATA_DIR / "current_latents.npy"),
        dtype=torch.float32
    )

    next_latents = torch.tensor(
        np.load(DATA_DIR / "next_latents.npy"),
        dtype=torch.float32
    )

    actions = np.load(DATA_DIR / "action_sequences.npy")

    split = int(len(current) * 0.8)

    # Compare action counts across the full dataset and both splits
    full_actions = np.load(DATA_DIR / "action_sequences.npy")

    full_left = full_actions[:, :, 2].sum(axis=1) > 0
    full_right = full_actions[:, :, 3].sum(axis=1) > 0

    print("\nFull Dataset Sequence Counts")
    print("----------------------------")
    print("Left sequences:", full_left.sum())
    print("Right sequences:", full_right.sum())
    print("Both Left and Right:", (full_left & full_right).sum())
    print("Neither Left nor Right:", (~(full_left | full_right)).sum())

    print("\nFull Dataset vs Holdout Action Counts")
    print("-------------------------------------")

    for name, data in [
        ("Full dataset", full_actions),
        ("Training data", full_actions[:split]),
        ("Holdout data", full_actions[split:])
    ]:
        print(f"\n{name}:")
        print("Forward:", data[:, :, 0].sum())
        print("Back:", data[:, :, 1].sum())
        print("Left:", data[:, :, 2].sum())
        print("Right:", data[:, :, 3].sum())

    # Use the holdout data for evaluation
    current = current[split:]
    next_latents = next_latents[split:]
    actions = actions[split:]

    # Channel order: forward, back, left, right
    left_present = actions[:, :, 2].sum(axis=1) > 0
    right_present = actions[:, :, 3].sum(axis=1) > 0

    left_only = left_present & ~right_present
    right_only = right_present & ~left_present
    both_present = left_present & right_present

    print("\nAction Sequence Counts")
    print("----------------------")
    print("Left-only sequences:", left_only.sum())
    print("Right-only sequences:", right_only.sum())
    print("Sequences containing both:", both_present.sum())
    print("Sequences containing left:", left_present.sum())
    print("Sequences containing right:", right_present.sum())

    model = LatentWorldModel().to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    def evaluate(mask):
        indices = np.where(mask)[0]

        if len(indices) == 0:
            return 0, None, None

        x = current[indices].to(DEVICE)
        y = next_latents[indices].to(DEVICE)

        action_batch = torch.tensor(
            actions[indices],
            dtype=torch.float32
        ).to(DEVICE)

        with torch.no_grad():
            prediction = x.clone()

            for step in range(action_batch.shape[1]):
                prediction = model(
                    prediction,
                    action_batch[:, step, :]
                )

            model_mse = torch.mean((prediction - y) ** 2).item()
            baseline_mse = torch.mean((x - y) ** 2).item()

        return len(indices), model_mse, baseline_mse

    left_count, left_mse, left_baseline = evaluate(left_only)
    right_count, right_mse, right_baseline = evaluate(right_only)

    print("\nActual Left-Right Evaluation")
    print("----------------------------")
    print("Left-only samples:", left_count)
    print("Right-only samples:", right_count)

    print("\nLeft Model MSE:", left_mse)
    print("Left Baseline MSE:", left_baseline)

    print("\nRight Model MSE:", right_mse)
    print("Right Baseline MSE:", right_baseline)


if __name__ == "__main__":
    main()
