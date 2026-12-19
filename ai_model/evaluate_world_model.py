
import torch
import torch.nn as nn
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

    next_latent = torch.tensor(
        np.load(DATA_DIR / "next_latents.npy"),
        dtype=torch.float32
    )

    actions = torch.tensor(
        np.load(DATA_DIR / "action_sequences.npy"),
        dtype=torch.float32
    )

    # Use the same chronological holdout as training
    split = int(len(current) * 0.8)

    test_current = current[split:].to(DEVICE)
    test_next = next_latent[split:].to(DEVICE)
    test_actions = actions[split:].to(DEVICE)

    model = LatentWorldModel(
        latent_dim=128,
        action_dim=4,
        hidden_dim=256
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    criterion = nn.MSELoss()

    # Model prediction after all 10 actions
    with torch.no_grad():
        predicted = test_current

        for step in range(test_actions.shape[1]):
            predicted = model(predicted, test_actions[:, step, :])

        model_loss = criterion(predicted, test_next).item()

        # Baseline: predict no change
        baseline_loss = criterion(test_current, test_next).item()

    print("Evaluation results")
    print("-------------------")
    print("Test samples:", len(test_current))
    print(f"World Model MSE: {model_loss:.6f}")
    print(f"Persistence baseline MSE: {baseline_loss:.6f}")

    if model_loss < baseline_loss:
        improvement = (baseline_loss - model_loss) / baseline_loss * 100
        print(f"Improvement over baseline: {improvement:.2f}%")
        print("Result: World Model beats the baseline.")
    else:
        print("Result: World Model does not beat the baseline yet.")


if __name__ == "__main__":
    main()
