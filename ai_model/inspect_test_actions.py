
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "validation"

data = np.load(DATA_DIR / "validation_split.npz")

indices = data["test_indices"]
actions = data["test_actions"]

action_names = ["Forward", "Back", "Left", "Right"]

print("\nTEST ACTION SEQUENCE INSPECTION")
print("--------------------------------")

for i, sample_index in enumerate(indices):
    print(f"\nSample Index: {sample_index}")

    for j, name in enumerate(action_names):
        values = actions[i, :, j]
        active_steps = np.where(values > 0)[0]

        print(f"{name}: {len(active_steps)} active steps")
        print("Active step positions:", active_steps.tolist())
