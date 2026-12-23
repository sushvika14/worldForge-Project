"""Evaluates the trained WorldForge Action-Conditioned DiT & generates report plots."""

from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ID_TO_ACTION
from worldforge.rollout import WorldForgeRolloutEngine, from_model_tensor


def compute_psnr(a: np.ndarray, b: np.ndarray, peak: float = 2.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(peak) - 10.0 * math.log10(mse)


def evaluate():
    models_dir = PROJECT_ROOT / "models"
    ckpt_path = models_dir / "worldforge_dit_trained.npz"
    hist_path = models_dir / "training_history.json"
    data_path = PROJECT_ROOT / "dataset" / "warehouse_dataset.npz"

    engine = WorldForgeRolloutEngine(ckpt_path, ddim_steps=8)
    data = np.load(data_path)
    prev_val = (data["prev_frames_val"].astype(np.float32) / 127.5) - 1.0
    next_val = (data["next_frames_val"].astype(np.float32) / 127.5) - 1.0
    act_val = data["actions_val"].astype(np.int64)
    ep_val = data["episode_ids_val"].astype(np.int64)

    # 1. Plot training curve
    with open(hist_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    hist = saved["history"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    axes[0].plot(hist["epochs"], hist["train_loss"], label="Train MSE", linewidth=2, color="#1f6feb")
    axes[0].plot(hist["epochs"], hist["val_loss"], label="Val MSE", linewidth=2, color="#e85d04")
    axes[0].set_title("Diffusion Residual Loss (MSE)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE ([-1, 1] scale)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(hist["epochs"], hist["train_psnr"], label="Train PSNR (dB)", linewidth=2, color="#1f6feb")
    axes[1].plot(hist["epochs"], hist["val_psnr"], label="Val PSNR (dB)", linewidth=2, color="#2b9348")
    axes[1].set_title("Reconstruction Quality (PSNR)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    metrics_png = models_dir / "training_metrics.png"
    fig.savefig(metrics_png, bbox_inches="tight")
    plt.close(fig)

    # 2. Multi-step autoregressive rollout on a held-out validation episode
    first_val_ep = int(ep_val[0])
    ep_mask = np.where(ep_val == first_val_ep)[0][:6]
    rng = np.random.default_rng(7)

    curr = prev_val[ep_mask[0]].copy()
    gt_frames = [from_model_tensor(prev_val[ep_mask[0]], out_size=128)]
    pred_frames = [from_model_tensor(curr, out_size=128)]
    labels = ["Start"]
    step_psnrs = []
    single_step_psnrs = []

    for idx in ep_mask:
        act_name = ID_TO_ACTION[int(act_val[idx])]
        # Autoregressive rollout step
        curr, _ = engine.predict_next_frame(curr, act_name, ddim_steps=8, rng=rng)
        gt = next_val[idx]
        step_psnrs.append(compute_psnr(curr, gt))
        # Single-step teacher-forced check
        tf_pred, _ = engine.predict_next_frame(prev_val[idx], act_name, ddim_steps=8, rng=rng)
        single_step_psnrs.append(compute_psnr(tf_pred, gt))

        gt_frames.append(from_model_tensor(gt, out_size=128))
        pred_frames.append(from_model_tensor(curr, out_size=128))
        labels.append(act_name.replace("MOVE_", "").replace("_OBJECT", ""))

    # Save visual comparison grid: Row 1 = Ground Truth, Row 2 = DiT Autoregressive Rollout
    n_cols = len(gt_frames)
    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 1.9, 4.1), dpi=150)
    for c in range(n_cols):
        axes[0, c].imshow(gt_frames[c])
        axes[0, c].set_title(labels[c], fontsize=8.5, fontweight="bold")
        axes[0, c].axis("off")
        axes[1, c].imshow(pred_frames[c])
        if c == 0:
            axes[1, c].set_title("DiT Init", fontsize=8)
        else:
            axes[1, c].set_title(f"{step_psnrs[c-1]:.1f} dB", fontsize=8, color="#1f6feb")
        axes[1, c].axis("off")

    axes[0, 0].text(-18, 64, "Ground\nTruth", va="center", ha="right", fontsize=9, fontweight="bold", rotation=90)
    axes[1, 0].text(-18, 64, "DiT\nRollout", va="center", ha="right", fontsize=9, fontweight="bold", rotation=90)
    fig.suptitle(f"Held-Out Validation Episode #{first_val_ep}: 6-Step Autoregressive DDIM Rollout", fontsize=11, fontweight="bold")
    plt.tight_layout()
    rollout_png = models_dir / "rollout_comparison.png"
    fig.savefig(rollout_png, bbox_inches="tight")
    plt.close(fig)

    # Save summary JSON
    report = {
        "val_episode_id": first_val_ep,
        "ddim_steps": 8,
        "single_step_mean_psnr_db": round(float(np.mean(single_step_psnrs)), 3),
        "autoregressive_step_psnrs_db": [round(p, 3) for p in step_psnrs],
        "autoregressive_mean_psnr_db": round(float(np.mean(step_psnrs)), 3),
        "actions_tested": labels[1:],
    }
    with open(models_dir / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Evaluation complete:")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate()
