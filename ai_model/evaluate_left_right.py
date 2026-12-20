
import torch
import numpy as np
from pathlib import Path
from latent_world_model import LatentWorldModel

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "processed" / "latent_training"
MODEL_PATH = ROOT / "models" / "latent_world_model.pth"

DEVICE = torch.device("cpu")


def main():
    current = torch.tensor(
        np.load(DATA_DIR / "current_latents.npy"),
        dtype=torch.float32
    )

    next_latents = torch.tensor(
        np.load(DATA_DIR / "next_latents.npy"),
        dtype=torch.float32
    )

    actions = np.load(DATA_DIR / "action_sequences.npy")
    split = int(len(current) * 0.8)

    print("\nFull Dataset vs Holdout Action Counts")
    print("-------------------------------------")

    for name, data in [
        ("Full dataset", actions),
        ("Training data", actions[:split]),
        ("Holdout data", actions[split:])
    ]:
        print(f"\n{name}:")
        for i, action_name in enumerate(["Forward", "Back", "Left", "Right"]):
            print(f"{action_name}:", data[:, :, i].sum())

    current = current[split:]
    next_latents = next_latents[split:]
    actions = actions[split:]

    left_present = actions[:, :, 2].sum(axis=1) > 0
    right_present = actions[:, :, 3].sum(axis=1) > 0
    forward_present = actions[:, :, 0].sum(axis=1) > 0
    back_present = actions[:, :, 1].sum(axis=1) > 0

    left_only = (
        left_present
        & ~forward_present
        & ~back_present
        & ~right_present
    )

    right_only = (
        right_present
        & ~forward_present
        & ~back_present
        & ~left_present
    )

    both_present = left_present & right_present

    print("\nAction Sequence Counts")
    print("----------------------")
    print("Pure Left sequences:", left_only.sum())
    print("Pure Left indices:", np.where(left_only)[0] + split)
    print("Pure Right sequences:", right_only.sum())
    print("Pure Right indices:", np.where(right_only)[0] + split)
    print("Sequences containing both:", both_present.sum())
    print("Sequences containing left:", left_present.sum())
    print("Sequences containing right:", right_present.sum())

    model = LatentWorldModel().to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    def evaluate(mask):
        indices = np.where(mask)[0]

        if len(indices) == 0:
            return 0, None, None

        x = current[indices].to(DEVICE)
        y = next_latents[indices].to(DEVICE)

        action_batch = torch.tensor(
            actions[indices],
            dtype=torch.float32
        ).to(DEVICE)

        with torch.no_grad():
            prediction = x.clone()

            for step in range(action_batch.shape[1]):
                prediction = model(
                    prediction,
                    action_batch[:, step, :]
                )

            model_mse = torch.mean((prediction - y) ** 2).item()
            baseline_mse = torch.mean((x - y) ** 2).item()

        return len(indices), model_mse, baseline_mse

    left_count, left_mse, left_baseline = evaluate(left_only)
    right_count, right_mse, right_baseline = evaluate(right_only)

    print("\nPure Left-Right Evaluation")
    print("--------------------------")
    print("Pure Left samples:", left_count)
    print("Left Model MSE:", left_mse)
    print("Left Baseline MSE:", left_baseline)
    print("Pure Right samples:", right_count)
    print("Right Model MSE:", right_mse)
    print("Right Baseline MSE:", right_baseline)


if __name__ == "__main__":
    main()
