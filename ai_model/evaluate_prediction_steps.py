
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset/processed/validation"
MODEL_PATH = ROOT / "models/latent_world_model_v2.pth"

data = np.load(DATA_DIR / "validation_split.npz")

current = torch.tensor(data["test_current"], dtype=torch.float32)
target = torch.tensor(data["test_next"], dtype=torch.float32)
actions = torch.tensor(data["test_actions"], dtype=torch.float32)

model = LatentWorldModel()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

criterion = nn.MSELoss()

with torch.no_grad():

    predicted = current.clone()

    print("Prediction error at each action step")
    print("------------------------------------")

    for step in range(actions.shape[1]):

        predicted = model(predicted, actions[:, step, :])

        # Intermediate predictions are diagnostic only.
        # The target is the final next latent.
        if step in [0, 2, 4, 6, 8, 9]:
            mse = criterion(predicted, target).item()
            print(f"After step {step + 1}: MSE = {mse:.6f}")

    baseline = criterion(current, target).item()

    print(f"\nPersistence baseline: {baseline:.6f}")
