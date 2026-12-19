
import torch
import numpy as np
from pathlib import Path

from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"
MODEL_PATH = ROOT / "models" / "latent_world_model.pth"

DEVICE = torch.device("cpu")

ACTION_NAMES = ["Forward", "Back", "Left", "Right"]


def main():
    current = torch.tensor(
        np.load(DATA_DIR / "current_latents.npy"),
        dtype=torch.float32
    )

    model = LatentWorldModel(
        latent_dim=128,
        action_dim=4,
        hidden_dim=256
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    # Use the same held-out samples
    split = int(len(current) * 0.8)
    test_current = current[split:].to(DEVICE)

    print("Action effect analysis")
    print("----------------------")

    with torch.no_grad():
        for index, name in enumerate(ACTION_NAMES):

            action = torch.zeros(
                (len(test_current), 4),
                dtype=torch.float32
            )

            action[:, index] = 1.0

            predicted = test_current

            # Apply the same action for 10 steps
            for _ in range(10):
                predicted = model(predicted, action)

            change = torch.mean(
                torch.abs(predicted - test_current)
            ).item()

            print(f"{name}: Mean latent change = {change:.6f}")


if __name__ == "__main__":
    main()
