
import torch
import numpy as np
from pathlib import Path
import sys


# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Import VAE from src/vae_model.py
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from vae_model import VAE


# Dataset and model paths
DATA_DIR = ROOT / "dataset" / "processed" / "preprocessed"
MODEL_PATH = ROOT / "models" / "vae_model_v2.pth"
OUTPUT_DIR = ROOT / "dataset" / "processed" / "latents"


def main():

    device = torch.device("cpu")

    # Load all preprocessed frames
    files = sorted(DATA_DIR.glob("frame_*.npy"))

    if len(files) != 184:
        raise ValueError(
            f"Expected 184 frames, but found {len(files)}"
        )

    print("Total frames found:", len(files))

    # Load trained VAE model
    model = VAE(latent_dim=128).to(device)

    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    latents = []

    # Extract deterministic latent vectors (mu)
    with torch.no_grad():

        for index, file in enumerate(files):

            image = np.load(file).astype(np.float32)

            if image.shape != (64, 64, 3):
                raise ValueError(
                    f"Unexpected shape in {file.name}: {image.shape}"
                )

            tensor = torch.from_numpy(image)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)
            tensor = tensor.to(device)

            _, mu, _ = model(tensor)

            latents.append(mu.squeeze(0).cpu().numpy())

            if (index + 1) % 20 == 0:
                print(f"Processed {index + 1}/{len(files)} frames")

    # Save latent vectors
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    latent_array = np.stack(latents).astype(np.float32)

    np.save(
        OUTPUT_DIR / "frame_latents.npy",
        latent_array
    )

    # Save corresponding frame names
    frame_names = np.array([file.name for file in files])

    np.save(
        OUTPUT_DIR / "frame_names.npy",
        frame_names
    )

    print("\nLatent extraction completed successfully!")
    print("Frames processed:", len(files))
    print("Latent shape:", latent_array.shape)
    print("Latent dimension: 128")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
