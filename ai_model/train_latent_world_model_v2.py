
import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "validation"
MODEL_DIR = ROOT / "models"

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)


def main():
    data = np.load(DATA_DIR / "validation_split.npz")

    train_current = torch.tensor(
        data["train_current"], dtype=torch.float32
    )
    train_next = torch.tensor(
        data["train_next"], dtype=torch.float32
    )
    train_actions = torch.tensor(
        data["train_actions"], dtype=torch.float32
    )

    test_current = data["test_current"]
    test_next = data["test_next"]
    test_actions = data["test_actions"]

    print("VALIDATION SPLIT CHECK")
    print("----------------------")
    print("Training samples:", len(train_current))
    print("Testing samples:", len(test_current))
    print("Test current shape:", test_current.shape)
    print("Test next shape:", test_next.shape)
    print("Test actions shape:", test_actions.shape)

    assert len(train_current) == 167
    assert len(test_current) == 4

    train_dataset = TensorDataset(
        train_current, train_actions, train_next
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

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
    history = []

    print("\nStarting World Model training...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for current, actions, target in train_loader:
            current = current.to(DEVICE)
            actions = actions.to(DEVICE)
            target = target.to(DEVICE)

            optimizer.zero_grad()

            predicted = current

            for step in range(actions.shape[1]):
                predicted = model(
                    predicted,
                    actions[:, step, :]
                )

            loss = criterion(predicted, target)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * current.size(0)

        average_loss = total_loss / len(train_dataset)

        history.append({
            "epoch": epoch + 1,
            "train_loss": average_loss
        })

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {average_loss:.6f}"
            )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        MODEL_DIR / "latent_world_model_v2.pth"
    )

    with open(
        MODEL_DIR / "world_model_v2_training_history.json",
        "w"
    ) as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed!")
    print("Model:", MODEL_DIR / "latent_world_model_v2.pth")
    print("Training history saved.")


if __name__ == "__main__":
    main()
