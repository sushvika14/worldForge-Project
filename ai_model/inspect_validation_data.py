import numpy as np
from pathlib import Path

DATA_DIR = Path("../dataset/processed/latent_training")

current = np.load(DATA_DIR / "current_latents.npy")
next_latents = np.load(DATA_DIR / "next_latents.npy")
actions = np.load(DATA_DIR / "action_sequences.npy")

print("CURRENT LATENTS:", current.shape)
print("NEXT LATENTS:", next_latents.shape)
print("ACTION SEQUENCES:", actions.shape)

print("\nAction distribution:")

action_names = ["Forward", "Back", "Left", "Right"]

for i, name in enumerate(action_names):
    print(f"{name}: {actions[:, :, i].sum():.0f}")

print("\nSequences containing each action:")

for i, name in enumerate(action_names):
    count = np.any(actions[:, :, i] > 0, axis=1).sum()
    print(f"{name}: {count}")

print("\nNaN checks:")
print("Current:", np.isnan(current).any())
print("Next:", np.isnan(next_latents).any())
print("Actions:", np.isnan(actions).any())