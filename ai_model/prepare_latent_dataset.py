
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LATENT_FILE = ROOT / "dataset/processed/latents/frame_latents.npy"
PAIR_FILE = ROOT / "dataset/processed/alignment/temporal_training_pairs.npz"
OUTPUT_DIR = ROOT / "dataset/processed/latent_training"

def main():
    latents = np.load(LATENT_FILE)
    pairs = np.load(PAIR_FILE)

    current_images = pairs["observation_t"]
    next_images = pairs["observation_t1"]
    actions = pairs["action_sequence"]

    current_latents = []
    next_latents = []

    for i in range(len(current_images)):
        current_index = i
        next_index = i + 1

        if not np.allclose(
            current_images[i],
            np.load(ROOT / "dataset/processed/preprocessed" /
                    f"frame_{current_index:05d}.npy")
        ):
            raise ValueError(f"Current frame mismatch at pair {i}")

        if not np.allclose(
            next_images[i],
            np.load(ROOT / "dataset/processed/preprocessed" /
                    f"frame_{next_index:05d}.npy")
        ):
            raise ValueError(f"Next frame mismatch at pair {i}")

        current_latents.append(latents[current_index])
        next_latents.append(latents[next_index])

    current_latents = np.stack(current_latents).astype(np.float32)
    next_latents = np.stack(next_latents).astype(np.float32)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(OUTPUT_DIR / "current_latents.npy", current_latents)
    np.save(OUTPUT_DIR / "next_latents.npy", next_latents)
    np.save(OUTPUT_DIR / "action_sequences.npy", actions)

    print("Latent training dataset prepared!")
    print("Current latents:", current_latents.shape)
    print("Next latents:", next_latents.shape)
    print("Action sequences:", actions.shape)

if __name__ == "__main__":
    main()
