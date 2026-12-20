
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

current = np.load(
    ROOT / "dataset/processed/latent_training/current_latents.npy"
)
next_latents = np.load(
    ROOT / "dataset/processed/latent_training/next_latents.npy"
)
actions = np.load(
    ROOT / "dataset/processed/latent_training/action_sequences.npy"
)

print("TEMPORAL DISTRIBUTION ANALYSIS")
print("=" * 45)

# Divide the 179 samples into chronological blocks
blocks = [
    (0, 30),
    (30, 60),
    (60, 90),
    (90, 120),
    (120, 150),
    (150, 179)
]

for start, end in blocks:

    c = current[start:end]
    n = next_latents[start:end]
    a = actions[start:end]

    transition = np.linalg.norm(n - c, axis=1)

    print(f"\nSamples {start}-{end - 1}")
    print("Current latent norm:", round(
        np.linalg.norm(c, axis=1).mean(), 4
    ))
    print("Transition magnitude:", round(
        transition.mean(), 4
    ))

    print("Action sequences:", {
        name: int(np.any(a[:, :, i] > 0, axis=1).sum())
        for i, name in enumerate(
            ["Forward", "Back", "Left", "Right"]
        )
    })
