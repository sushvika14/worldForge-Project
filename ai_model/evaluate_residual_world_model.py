
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

from latent_world_model_residual import ResidualLatentWorldModel
from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "validation"
MODEL_DIR = ROOT / "models"

DEVICE = torch.device("cpu")


def evaluate(model, current, actions, target):
    model.eval()

    with torch.no_grad():
        predicted = current.clone()

        for step in range(actions.shape[1]):
            predicted = model(
                predicted,
                actions[:, step, :]
            )

        errors = torch.mean(
            (predicted - target) ** 2,
            dim=1
        )

    return errors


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

    v2 = LatentWorldModel(
        latent_dim=128,
        action_dim=4,
        hidden_dim=256
    ).to(DEVICE)

    v3 = ResidualLatentWorldModel(
        latent_dim=128,
        action_dim=4,
        hidden_dim=256
    ).to(DEVICE)

    v2.load_state_dict(torch.load(
        MODEL_DIR / "latent_world_model_v2.pth",
        map_location=DEVICE,
        weights_only=True
    ))

    v3.load_state_dict(torch.load(
        MODEL_DIR / "residual_world_model_v3.pth",
        map_location=DEVICE,
        weights_only=True
    ))

    v2_errors = evaluate(v2, current, actions, target)
    v3_errors = evaluate(v3, current, actions, target)

    baseline_errors = torch.mean(
        (current - target) ** 2,
        dim=1
    )

    print("\nV2 vs V3 vs BASELINE")
    print("--------------------")

    print(f"V2 Overall MSE: {v2_errors.mean().item():.6f}")
    print(f"V3 Overall MSE: {v3_errors.mean().item():.6f}")
    print(f"Baseline MSE: {baseline_errors.mean().item():.6f}")

    print("\nINDIVIDUAL SAMPLE RESULTS")
    print("-------------------------")

    for i, index in enumerate(data["test_indices"]):
        print(f"\nSample {index}:")
        print(f"V2: {v2_errors[i].item():.6f}")
        print(f"V3: {v3_errors[i].item():.6f}")
        print(f"Baseline: {baseline_errors[i].item():.6f}")


if __name__ == "__main__":
    main()
