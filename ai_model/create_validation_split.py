
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"
OUTPUT_DIR = ROOT / "dataset" / "processed" / "validation"

current = np.load(DATA_DIR / "current_latents.npy")
next_latents = np.load(DATA_DIR / "next_latents.npy")
actions = np.load(DATA_DIR / "action_sequences.npy")

# Select pure Left and pure Right test samples
test_indices = np.array([22, 48, 134, 157])

# Exclude test samples and their adjacent samples from training
excluded_indices = set()

for idx in test_indices:
    excluded_indices.update([idx - 1, idx, idx + 1])

train_indices = np.array([
    i for i in range(len(current))
    if i not in excluded_indices
])

# Verify no adjacent-frame overlap
for test_idx in test_indices:
    assert test_idx - 1 not in train_indices
    assert test_idx not in train_indices
    assert test_idx + 1 not in train_indices

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.savez(
    OUTPUT_DIR / "validation_split.npz",
    train_indices=train_indices,
    test_indices=test_indices,
    excluded_indices=np.array(sorted(excluded_indices)),
    train_current=current[train_indices],
    train_next=next_latents[train_indices],
    train_actions=actions[train_indices],
    test_current=current[test_indices],
    test_next=next_latents[test_indices],
    test_actions=actions[test_indices],
)

print("VALIDATION SPLIT CREATED")
print("------------------------")
print("Training samples:", len(train_indices))
print("Testing samples:", len(test_indices))
print("Excluded samples:", len(excluded_indices))
print("Test indices:", test_indices)

for name, channel in zip(
    ["Forward", "Back", "Left", "Right"],
    range(4)
):
    train_count = np.any(
        actions[train_indices, :, channel] > 0,
        axis=1
    ).sum()

    test_count = np.any(
        actions[test_indices, :, channel] > 0,
        axis=1
    ).sum()

    print(f"{name}: Train={train_count}, Test={test_count}")

print("\nLeakage check: PASSED")
