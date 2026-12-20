import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

actions = np.load(
    ROOT / "dataset/processed/latent_training/action_sequences.npy"
)

names = ["Forward", "Back", "Left", "Right"]

print("TOTAL SAMPLES:", len(actions))

for i in range(len(actions)):
    counts = actions[i].sum(axis=0)
    active = [
        names[j]
        for j in range(4)
        if counts[j] > 0
    ]

    if "Left" in active or "Right" in active:
        print(
            f"Sample {i}: "
            f"Actions={active}, "
            f"Counts={counts.tolist()}"
        )