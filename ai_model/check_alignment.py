import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FRAME_DIR = ROOT / "dataset/processed/preprocessed"
PAIR_FILE = ROOT / "dataset/processed/alignment/temporal_training_pairs.npz"

data = np.load(PAIR_FILE)

pairs = len(data["observation_t"])
matched = 0

for i in range(pairs):
    current = np.load(FRAME_DIR / f"frame_{i:05d}.npy")
    next_frame = np.load(FRAME_DIR / f"frame_{i+1:05d}.npy")

    if np.allclose(current, data["observation_t"][i]):
        matched += 1

print("Current frame matches:", matched, "/", pairs)

next_matched = 0

for i in range(pairs):
    next_frame = np.load(FRAME_DIR / f"frame_{i+1:05d}.npy")

    if np.allclose(next_frame, data["observation_t1"][i]):
        next_matched += 1

print("Next frame matches:", next_matched, "/", pairs)