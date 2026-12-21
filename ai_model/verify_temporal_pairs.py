
import numpy as np
import zipfile
import io
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[1]

# File paths
PAIR_PATH = (
    ROOT / "dataset" / "processed" / "alignment"
    / "temporal_training_pairs.npz"
)

PREPROCESS_DIR = (
    ROOT / "dataset" / "processed" / "preprocessed"
)

LATENT_DIR = (
    ROOT / "dataset" / "processed" / "latents"
)

ZIP_PATH = (
    ROOT / "dataset" / "original"
    / "MineRLNavigate-v0.zip"
)

ARCHIVE_PATH = (
    "MineRLNavigate-v0/"
    "v3_absolute_grape_changeling-12_2293-4124/"
    "rendered.npz"
)


# Load temporal dataset
data = np.load(PAIR_PATH)

current = data["observation_t"]
actions = data["action_sequence"]
next_frames = data["observation_t1"]
action_names = data["action_names"]

print("\n========== TEMPORAL PAIR VERIFICATION ==========")

print("Current frames:", current.shape)
print("Action sequences:", actions.shape)
print("Next frames:", next_frames.shape)
print("Action names:", action_names)


# 1. Verify image pair correspondence
image_errors = []

for i in range(len(current)):

    current_file = np.load(
        PREPROCESS_DIR / f"frame_{i:05d}.npy"
    )

    next_file = np.load(
        PREPROCESS_DIR / f"frame_{i + 1:05d}.npy"
    )

    error = max(
        np.max(np.abs(current[i] - current_file)),
        np.max(np.abs(next_frames[i] - next_file))
    )

    image_errors.append(error)


print("\n========== IMAGE VERIFICATION ==========")
print("Pairs checked:", len(image_errors))
print("Maximum image difference:", np.max(image_errors))
print("All image pairs match:", np.allclose(image_errors, 0))


# 2. Verify latent transitions
latents = np.load(LATENT_DIR / "frame_latents.npy")

latent_errors = []

for i in range(len(current)):

    current_latent = latents[i]
    next_latent = latents[i + 1]

    latent_errors.append(
        np.mean(np.abs(next_latent - current_latent))
    )


print("\n========== LATENT VERIFICATION ==========")
print("Transitions checked:", len(latent_errors))
print("Average latent change:", np.mean(latent_errors))
print("Maximum latent change:", np.max(latent_errors))


# 3. Load original actions directly from ZIP
with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    original_bytes = archive.read(ARCHIVE_PATH)

original = np.load(io.BytesIO(original_bytes))


# Extract original action arrays
original_actions = np.stack(
    [
        original["action$forward"],
        original["action$back"],
        original["action$left"],
        original["action$right"]
    ],
    axis=1
)


# 4. Verify action alignment
stored_actions = actions

action_matches = 0
action_mismatches = 0

for i in range(len(stored_actions)):

    start = i * 10
    end = start + 10

    expected = original_actions[start:end]

    if np.array_equal(expected, stored_actions[i]):
        action_matches += 1
    else:
        action_mismatches += 1


print("\n========== ACTION ALIGNMENT VERIFICATION ==========")
print("Sequences checked:", len(stored_actions))
print("Matching sequences:", action_matches)
print("Mismatching sequences:", action_mismatches)
print("All actions aligned:", action_mismatches == 0)


# 5. Final result
print("\n========== VERIFICATION COMPLETE ==========")

if (
    np.allclose(image_errors, 0)
    and action_mismatches == 0
):
    print("SUCCESS: Image pairs and action alignment verified.")
else:
    print("WARNING: Some verification checks failed.")
