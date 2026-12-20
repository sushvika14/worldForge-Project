
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "validation"
MODEL_PATH = ROOT / "models" / "latent_world_model_v2.pth"

DEVICE = torch.device("cpu")


def main():
    data = np.load(DATA_DIR / "validation_split.npz")

    current = torch.tensor(
        data["test_current"], dtype=torch.float32
    )
    next_latents = torch.tensor(
        data["test_next"], dtype=torch.float32
    )
    actions = torch.tensor(
        data["test_actions"], dtype=torch.float32
    )

    model = LatentWorldModel(
        latent_dim=128,
        action_dim=4,
        hidden_dim=256
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )
    model.eval()

    criterion = nn.MSELoss()

    with torch.no_grad():
        predicted = current.clone()

        for step in range(actions.shape[1]):
            predicted = model(
                predicted,
                actions[:, step, :]
            )

        model_mse = criterion(predicted, next_latents).item()
        baseline_mse = criterion(current, next_latents).item()

    print("OVERALL TEST RESULTS")
    print("--------------------")
    print("Test samples:", len(current))
    print(f"World Model MSE: {model_mse:.6f}")
    print(f"Persistence Baseline MSE: {baseline_mse:.6f}")

    if model_mse < baseline_mse:
        improvement = (
            (baseline_mse - model_mse) / baseline_mse
        ) * 100
        print(f"Improvement over baseline: {improvement:.2f}%")
    else:
        difference = (
            (model_mse - baseline_mse) / baseline_mse
        ) * 100
        print(f"Worse than baseline: {difference:.2f}%")

    print("\nACTION-WISE RESULTS")
    print("-------------------")

    for i, name in enumerate(["Forward", "Back", "Left", "Right"]):
        mask = (actions[:, :, i] > 0).any(dim=1)
        count = mask.sum().item()

        if count > 0:
            action_model_mse = criterion(
                predicted[mask], next_latents[mask]
            ).item()

            action_baseline_mse = criterion(
                current[mask], next_latents[mask]
            ).item()

            print(f"\n{name}:")
            print("Samples:", count)
            print(f"Model MSE: {action_model_mse:.6f}")
            print(f"Baseline MSE: {action_baseline_mse:.6f}")
        else:
            print(f"\n{name}: No test samples")


if __name__ == "__main__":
    main()
