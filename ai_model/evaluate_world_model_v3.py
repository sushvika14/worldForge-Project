
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from latent_world_model import LatentWorldModel

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "dataset" / "processed" / "validation" / "validation_split_v2.npz"
MODEL_PATH = BASE_DIR.parent / "models" / "latent_world_model_v3_chrono.pth"

DEVICE = torch.device("cpu")

# Load test data only
data = np.load(DATA_PATH)

current = torch.tensor(data["test_current"], dtype=torch.float32)
next_latent = torch.tensor(data["test_next"], dtype=torch.float32)
actions = torch.tensor(data["test_actions"], dtype=torch.float32)

# Load trained V3 model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = LatentWorldModel(
    latent_dim=checkpoint["latent_dim"],
    action_dim=checkpoint["action_dim"],
    hidden_dim=checkpoint["hidden_dim"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# Sequential prediction
def predict_sequence(model, current_latent, action_sequence):
    prediction = current_latent

    for step in range(action_sequence.shape[1]):
        prediction = model(
            prediction,
            action_sequence[:, step, :]
        )

    return prediction


with torch.no_grad():
    predicted = predict_sequence(model, current, actions)

    model_mse = nn.functional.mse_loss(
        predicted, next_latent
    ).item()

    baseline_mse = nn.functional.mse_loss(
        current, next_latent
    ).item()


print("\n========== V3 TEST RESULTS ==========")
print("Test samples:", len(current))
print(f"World Model MSE: {model_mse:.6f}")
print(f"Persistence Baseline MSE: {baseline_mse:.6f}")

if model_mse < baseline_mse:
    improvement = (baseline_mse - model_mse) / baseline_mse * 100
    print(f"Improvement over baseline: {improvement:.2f}%")
else:
    difference = (model_mse - baseline_mse) / baseline_mse * 100
    print(f"Worse than baseline: {difference:.2f}%")


# Action-wise evaluation
action_names = ["Forward", "Back", "Left", "Right"]

print("\n========== ACTION-WISE RESULTS ==========")

for action_index, action_name in enumerate(action_names):

    # Select sequences where this action occurred
    mask = (actions[:, :, action_index] > 0).any(dim=1)

    count = int(mask.sum().item())

    print(f"\n{action_name}:")

    if count == 0:
        print("No test samples")
        continue

    action_model_mse = nn.functional.mse_loss(
        predicted[mask],
        next_latent[mask]
    ).item()

    action_baseline_mse = nn.functional.mse_loss(
        current[mask],
        next_latent[mask]
    ).item()

    print("Samples:", count)
    print(f"Model MSE: {action_model_mse:.6f}")
    print(f"Baseline MSE: {action_baseline_mse:.6f}")


print("\nV3 evaluation completed.")
