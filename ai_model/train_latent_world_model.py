
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
import json

from latent_world_model import LatentWorldModel


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"
MODEL_DIR = ROOT / "models"

CURRENT_FILE = DATA_DIR / "current_latents.npy"
NEXT_FILE = DATA_DIR / "next_latents.npy"
ACTION_FILE = DATA_DIR / "action_sequences.npy"

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")


def main():

    # Load prepared training data
    current = np.load(CURRENT_FILE)
    next_latent = np.load(NEXT_FILE)
    actions = np.load(ACTION_FILE)

    print("Loaded dataset:")
    print("Current:", current.shape)
    print("Next:", next_latent.shape)
    print("Actions:", actions.shape)

    # Convert to tensors
    current = torch.tensor(current, dtype=torch.float32)
    next_latent = torch.tensor(next_latent, dtype=torch.float32)
    actions = torch.tensor(actions, dtype=torch.float32)

    # Chronological train/test split
    split = int(len(current) * 0.8)

    train_dataset = TensorDataset(
        current[:split],
        actions[:split],
        next_latent[:split]
    )

    test_current = current[split:]
    test_actions = actions[split:]
    test_next = next_latent[split:]

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Initialize model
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

    best_test_loss = float("inf")
    history = []

    print("\nStarting World Model training...")

    for epoch in range(EPOCHS):

        model.train()
        total_train_loss = 0.0

        for batch_current, batch_actions, batch_next in train_loader:

            batch_current = batch_current.to(DEVICE)
            batch_actions = batch_actions.to(DEVICE)
            batch_next = batch_next.to(DEVICE)

            optimizer.zero_grad()

            # Process all 10 actions sequentially
            predicted = batch_current

            for step in range(batch_actions.shape[1]):
                action = batch_actions[:, step, :]
                predicted = model(predicted, action)

            # Compare final prediction with actual next latent
            loss = criterion(predicted, batch_next)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = total_train_loss / len(train_loader)

        # Evaluate on held-out chronological data
        model.eval()

        with torch.no_grad():

            predicted = test_current.to(DEVICE)

            for step in range(test_actions.shape[1]):
                action = test_actions[:, step, :].to(DEVICE)
                predicted = model(predicted, action)

            test_loss = criterion(
                predicted,
                test_next.to(DEVICE)
            ).item()

        history.append({
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "test_loss": test_loss
        })

        if test_loss < best_test_loss:

            best_test_loss = test_loss

            MODEL_DIR.mkdir(parents=True, exist_ok=True)

            torch.save(
                model.state_dict(),
                MODEL_DIR / "latent_world_model.pth"
            )

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {average_train_loss:.6f} | "
                f"Test Loss: {test_loss:.6f}"
            )

    # Save training history
    with open(
        MODEL_DIR / "world_model_training_history.json",
        "w"
    ) as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed!")
    print("Best test loss:", best_test_loss)
    print("Model saved:", MODEL_DIR / "latent_world_model.pth")
    print("Training history saved.")


if __name__ == "__main__":
    main()
