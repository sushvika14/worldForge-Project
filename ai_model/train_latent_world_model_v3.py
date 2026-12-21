
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from latent_world_model import LatentWorldModel


# ---------------- CONFIGURATION ----------------

SEED = 42
EPOCHS = 200
BATCH_SIZE = 16
LEARNING_RATE = 0.0005
PATIENCE = 25

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "dataset" / "processed" / "validation" / "validation_split_v2.npz"
MODEL_DIR = BASE_DIR.parent / "models"

MODEL_PATH = MODEL_DIR / "latent_world_model_v3_chrono.pth"
HISTORY_PATH = BASE_DIR / "world_model_v3_chrono_history.json"

DEVICE = torch.device("cpu")


# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------- LOAD DATA ----------------

print("\nLoading chronological dataset...")

data = np.load(DATA_PATH)

train_current = torch.tensor(data["train_current"], dtype=torch.float32)
train_next = torch.tensor(data["train_next"], dtype=torch.float32)
train_actions = torch.tensor(data["train_actions"], dtype=torch.float32)

val_current = torch.tensor(data["validation_current"], dtype=torch.float32)
val_next = torch.tensor(data["validation_next"], dtype=torch.float32)
val_actions = torch.tensor(data["validation_actions"], dtype=torch.float32)

print("Training samples:", len(train_current))
print("Validation samples:", len(val_current))
print("Action sequence length:", train_actions.shape[1])
print("Latent dimension:", train_current.shape[1])


# ---------------- DATA LOADERS ----------------

train_dataset = TensorDataset(
    train_current,
    train_actions,
    train_next
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ---------------- MODEL ----------------

model = LatentWorldModel(
    latent_dim=128,
    action_dim=4,
    hidden_dim=256
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.MSELoss()

best_val_loss = float("inf")
epochs_without_improvement = 0

history = {
    "train_loss": [],
    "validation_loss": []
}

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- SEQUENTIAL PREDICTION ----------------

def predict_sequence(model, current_latent, actions):
    """
    Apply all 10 actions sequentially.
    Each action has shape (batch_size, 4).
    """

    predicted_latent = current_latent

    for step in range(actions.shape[1]):
        action = actions[:, step, :]
        predicted_latent = model(predicted_latent, action)

    return predicted_latent


# ---------------- TRAINING ----------------

print("\nStarting World Model V3 training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0.0

    for current, actions, target in train_loader:

        current = current.to(DEVICE)
        actions = actions.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()

        prediction = predict_sequence(
            model,
            current,
            actions
        )

        loss = criterion(prediction, target)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_train_loss += loss.item() * current.size(0)

    train_loss = total_train_loss / len(train_dataset)


    # ---------------- VALIDATION ----------------

    model.eval()

    with torch.no_grad():

        val_prediction = predict_sequence(
            model,
            val_current.to(DEVICE),
            val_actions.to(DEVICE)
        )

        val_loss = criterion(
            val_prediction,
            val_next.to(DEVICE)
        ).item()


    history["train_loss"].append(train_loss)
    history["validation_loss"].append(val_loss)


    # ---------------- CHECKPOINT ----------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "latent_dim": 128,
                "action_dim": 4,
                "hidden_dim": 256,
                "best_validation_loss": best_val_loss,
                "epoch": epoch + 1,
                "seed": SEED
            },
            MODEL_PATH
        )

        status = "Best model saved"

    else:
        epochs_without_improvement += 1
        status = ""

    print(
        f"Epoch [{epoch + 1:03d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} | "
        f"Validation Loss: {val_loss:.6f} | "
        f"{status}"
    )


    # ---------------- EARLY STOPPING ----------------

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ---------------- SAVE HISTORY ----------------

with open(HISTORY_PATH, "w") as file:
    json.dump(history, file, indent=4)


print("\n========== TRAINING COMPLETE ==========")
print("Best validation loss:", round(best_val_loss, 6))
print("Best model:", MODEL_PATH)
print("Training history:", HISTORY_PATH)
print("Original V2 checkpoint was not modified.")
