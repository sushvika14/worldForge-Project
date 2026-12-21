
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"

actions = np.load(DATA_DIR / "action_sequences.npy")

names = ["Forward", "Back", "Left", "Right"]

# Divide the 179 sequences into 10 chronological blocks
blocks = np.array_split(np.arange(len(actions)), 10)

for block_number, indices in enumerate(blocks, 1):
    print(f"\nBlock {block_number}: "
          f"Samples {indices[0]} to {indices[-1]}")

    for channel, name in enumerate(names):
        count = np.any(
            actions[indices, :, channel] > 0,
            axis=1
        ).sum()

        print(f"  {name}: {count}")

print("\nTotal sequences:", len(actions))
