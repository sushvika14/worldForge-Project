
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

    test_indices = data["test_indices"]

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

    with torch.no_grad():
        predicted = current.clone()

        for step in range(actions.shape[1]):
            predicted = model(
                predicted,
                actions[:, step, :]
            )

        model_errors = torch.mean(
            (predicted - next_latents) ** 2,
            dim=1
        )

        baseline_errors = torch.mean(
            (current - next_latents) ** 2,
            dim=1
        )

    action_names = ["Forward", "Back", "Left", "Right"]

    print("\nINDIVIDUAL TEST SAMPLE ANALYSIS")
    print("--------------------------------")

    for i in range(len(current)):
        active_actions = [
            action_names[j]
            for j in range(4)
            if torch.any(actions[i, :, j] > 0).item()
        ]

        print(f"\nSample index: {test_indices[i]}")
        print("Action:", ", ".join(active_actions))
        print(f"Model MSE: {model_errors[i].item():.6f}")
        print(f"Baseline MSE: {baseline_errors[i].item():.6f}")

        if model_errors[i] < baseline_errors[i]:
            print("Result: Model performed better")
        else:
            print("Result: Baseline performed better")


if __name__ == "__main__":
    main()
