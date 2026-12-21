
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR.parent
    / "dataset"
    / "processed"
    / "validation"
    / "validation_split_v2.npz"
)

data = np.load(DATA_PATH)

print("\n========== LATENT DATA DIAGNOSTICS ==========")

for split in ["train", "validation", "test"]:

    current = data[f"{split}_current"]
    next_latent = data[f"{split}_next"]
    actions = data[f"{split}_actions"]

    print(f"\n--- {split.upper()} ---")

    print("Samples:", len(current))

    print("\nCurrent latent:")
    print("Mean:", np.mean(current))
    print("Std:", np.std(current))
    print("Min:", np.min(current))
    print("Max:", np.max(current))

    print("\nNext latent:")
    print("Mean:", np.mean(next_latent))
    print("Std:", np.std(next_latent))
    print("Min:", np.min(next_latent))
    print("Max:", np.max(next_latent))

    difference = next_latent - current

    print("\nLatent transition:")
    print("Mean absolute change:", np.mean(np.abs(difference)))
    print("Transition MSE:", np.mean(difference ** 2))

    print("\nAction statistics:")

    action_names = ["Forward", "Back", "Left", "Right"]

    for i, name in enumerate(action_names):
        active_steps = int(np.sum(actions[:, :, i]))
        active_sequences = int(np.sum(np.any(actions[:, :, i] > 0, axis=1)))

        print(
            f"{name}: active steps={active_steps}, "
            f"active sequences={active_sequences}"
        )

    print("\nNaN values:")
    print("Current:", np.isnan(current).sum())
    print("Next:", np.isnan(next_latent).sum())

print("\n========== DIAGNOSTICS COMPLETE ==========")
