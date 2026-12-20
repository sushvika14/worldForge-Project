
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

    current = torch.tensor(data["test_current"], dtype=torch.float32)
    target = torch.tensor(data["test_next"], dtype=torch.float32)
    actions = torch.tensor(data["test_actions"], dtype=torch.float32)
    indices = data["test_indices"]

    model = LatentWorldModel(
        latent_dim=128,
        action_dim=4,
        hidden_dim=256
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    with torch.no_grad():
        predicted = current.clone()

        print("\nPREDICTION DRIFT ANALYSIS")
        print("-------------------------")

        for step in range(actions.shape[1]):
            predicted = model(predicted, actions[:, step, :])

            errors = torch.mean(
                (predicted - target) ** 2,
                dim=1
            )

            print(f"\nAfter action step {step + 1}:")

            for i in range(len(indices)):
                print(
                    f"Sample {indices[i]}: "
                    f"{errors[i].item():.6f}"
                )


if __name__ == "__main__":
    main()
