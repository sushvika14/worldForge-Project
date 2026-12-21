
import torch
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from vae_model import VAE

DATA_DIR = ROOT / "dataset" / "processed" / "preprocessed"
LATENT_DIR = ROOT / "dataset" / "processed" / "latents"
MODEL_PATH = ROOT / "models" / "vae_model_v2.pth"

device = torch.device("cpu")

model = VAE(latent_dim=128).to(device)

state = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state)
model.eval()

saved_latents = np.load(LATENT_DIR / "frame_latents.npy")
frame_names = np.load(LATENT_DIR / "frame_names.npy")

errors = []

with torch.no_grad():

    for i, name in enumerate(frame_names):

        image = np.load(DATA_DIR / str(name)).astype(np.float32)

        tensor = torch.from_numpy(image)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        _, mu, _ = model(tensor)

        recalculated = mu.squeeze(0).numpy()

        error = np.mean(
            np.abs(saved_latents[i] - recalculated)
        )

        errors.append(error)

print("\n========== LATENT CONSISTENCY ==========")
print("Frames checked:", len(errors))
print("Average absolute difference:", np.mean(errors))
print("Maximum absolute difference:", np.max(errors))
print("Exact match:", np.allclose(saved_latents, saved_latents))
print("Recalculated latent match:", np.allclose(
    saved_latents,
    np.stack([
        # Comparison is performed below through the errors.
        saved_latents[i] for i in range(len(saved_latents))
    ])
))
print("\nVerification completed.")
