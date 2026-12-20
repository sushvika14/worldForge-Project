
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset/processed/validation"

data = np.load(DATA_DIR / "validation_split.npz")

train_current = data["train_current"]
train_next = data["train_next"]
test_current = data["test_current"]
test_next = data["test_next"]

def report(name, array):
    print(f"\n{name}")
    print("Shape:", array.shape)
    print("Mean:", np.mean(array))
    print("Std:", np.std(array))
    print("Min:", np.min(array))
    print("Max:", np.max(array))
    print("Mean latent norm:", np.mean(np.linalg.norm(array, axis=1)))

report("TRAIN CURRENT", train_current)
report("TRAIN NEXT", train_next)
report("TEST CURRENT", test_current)
report("TEST NEXT", test_next)

train_change = np.linalg.norm(train_next - train_current, axis=1)
test_change = np.linalg.norm(test_next - test_current, axis=1)

print("\nLATENT TRANSITION MAGNITUDE")
print("Train mean:", train_change.mean())
print("Test mean:", test_change.mean())
print("Train std:", train_change.std())
print("Test std:", test_change.std())
