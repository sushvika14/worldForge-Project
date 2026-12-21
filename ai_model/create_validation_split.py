
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"
OUTPUT_DIR = ROOT / "dataset" / "processed" / "validation"

current = np.load(DATA_DIR / "current_latents.npy")
next_latents = np.load(DATA_DIR / "next_latents.npy")
actions = np.load(DATA_DIR / "action_sequences.npy")

assert len(current) == len(next_latents) == len(actions) == 179

# Chronological split with one excluded sequence between sections.
train_indices = np.arange(0, 107)
validation_indices = np.arange(108, 125)
test_indices = np.arange(126, 144)

excluded_indices = np.array([107, 125])

# Confirm no overlapping samples.
assert set(train_indices).isdisjoint(validation_indices)
assert set(train_indices).isdisjoint(test_indices)
assert set(validation_indices).isdisjoint(test_indices)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.savez(
    OUTPUT_DIR / "validation_split_v2.npz",
    train_indices=train_indices,
    validation_indices=validation_indices,
    test_indices=test_indices,
    excluded_indices=excluded_indices,

    train_current=current[train_indices],
    train_next=next_latents[train_indices],
    train_actions=actions[train_indices],

    validation_current=current[validation_indices],
    validation_next=next_latents[validation_indices],
    validation_actions=actions[validation_indices],

    test_current=current[test_indices],
    test_next=next_latents[test_indices],
    test_actions=actions[test_indices],
)

names = ["Forward", "Back", "Left", "Right"]

print("CHRONOLOGICAL SPLIT CREATED")
print("---------------------------")
print("Training:", len(train_indices))
print("Validation:", len(validation_indices))
print("Testing:", len(test_indices))
print("Excluded:", len(excluded_indices))

for name, channel in zip(names, range(4)):
    train_count = np.any(actions[train_indices, :, channel] > 0, axis=1).sum()
    val_count = np.any(actions[validation_indices, :, channel] > 0, axis=1).sum()
    test_count = np.any(actions[test_indices, :, channel] > 0, axis=1).sum()

    print(
        f"{name}: Train={train_count}, "
        f"Validation={val_count}, Test={test_count}"
    )

print("\nSplit saved as validation_split_v2.npz")
