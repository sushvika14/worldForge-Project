
import torch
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
    target = torch.tensor(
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

    print("\nPREDICTION MODE COMPARISON")
    print("--------------------------")

    with torch.no_grad():

        # One-step prediction for each action position
        for step in [0, 3, 6, 9]:
            one_step = model(
                current,
                actions[:, step, :]
            )

            mse = torch.mean(
                (one_step - target) ** 2
            ).item()

            print(
                f"One-step prediction at action "
                f"{step + 1}: {mse:.6f}"
            )

        # Ten-step autoregressive prediction
        predicted = current.clone()

        for step in range(actions.shape[1]):
            predicted = model(
                predicted,
                actions[:, step, :]
            )

        multi_step_mse = torch.mean(
            (predicted - target) ** 2
        ).item()

        baseline_mse = torch.mean(
            (current - target) ** 2
        ).item()

    print("\nFINAL COMPARISON")
    print("----------------")
    print(f"Multi-step MSE: {multi_step_mse:.6f}")
    print(f"Persistence baseline: {baseline_mse:.6f}")


if __name__ == "__main__":
    main()
