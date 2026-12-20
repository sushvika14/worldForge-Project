
import zipfile
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = ROOT / "dataset/original/MineRLNavigate-v0.zip"
EPISODE = (
    "MineRLNavigate-v0/"
    "v3_absolute_grape_changeling-12_2293-4124/"
)

PAIR_FILE = (
    ROOT / "dataset/processed/alignment/"
    "temporal_training_pairs.npz"
)

with zipfile.ZipFile(ZIP_PATH) as z:
    with z.open(EPISODE + "rendered.npz") as f:
        original = np.load(f)

        action_names = ["forward", "back", "left", "right"]

        original_actions = np.stack(
            [original[f"action${name}"] for name in action_names],
            axis=1
        )

pairs = np.load(PAIR_FILE)
stored_actions = pairs["action_sequence"]

print("Original action shape:", original_actions.shape)
print("Stored action shape:", stored_actions.shape)

# Compare each stored 10-step sequence with original actions.
matches = 0
mismatches = []

for i in range(len(stored_actions)):
    start = i * 10
    expected = original_actions[start:start + 10]

    if np.array_equal(expected, stored_actions[i]):
        matches += 1
    else:
        mismatches.append(i)

print("\nAction sequence matches:", matches, "/", len(stored_actions))
print("Mismatched sequences:", len(mismatches))
print("First mismatched indices:", mismatches[:10])

if matches == len(stored_actions):
    print("\nRESULT: All stored action sequences match original actions.")
else:
    print("\nRESULT: Action alignment needs correction.")
