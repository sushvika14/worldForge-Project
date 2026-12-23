"""Trains the WorldForge Action-Conditioned DiT (pure NumPy) on the Warehouse Dataset."""

from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ACTIONS, WorldForgeConfig
from worldforge.diffusion import DiffusionSchedule
from worldforge.dit_numpy import ActionConditionedDiTNumPy


def psnr_from_mse(mse: float, peak: float = 2.0) -> float:
    """Computes PSNR (dB) for frames normalized to [-1, 1] (peak-to-peak range = 2.0)."""
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(peak) - 10.0 * math.log10(mse)


def verify_gradients(model: ActionConditionedDiTNumPy):
    """Quick finite-difference check on a couple of parameters to confirm analytical backprop."""
    rng = np.random.default_rng(123)
    prev_f = rng.standard_normal((2, model.image_size, model.image_size, model.channels)).astype(np.float32) * 0.2
    delta = rng.standard_normal((2, model.image_size, model.image_size, model.channels)).astype(np.float32) * 0.2
    noisy = rng.standard_normal((2, model.image_size, model.image_size, model.channels)).astype(np.float32) * 0.2
    act = np.array([1, 3], dtype=np.int64)
    t = np.array([12, 47], dtype=np.int64)

    loss, grads = model.loss_and_backward(noisy, prev_f, act, t, delta)
    eps = 1e-3
    # Check W_out[0, 0] and action_emb[1, 0]
    for name, idx in [("W_out", (0, 0)), ("action_emb", (1, 0)), ("b0_W_ada", (0, 0))]:
        orig = model.params[name][idx]
        model.params[name][idx] = orig + eps
        l_pos, _ = model.forward(noisy, prev_f, act, t, cache=False)
        loss_pos = float(np.mean((l_pos - delta) ** 2))
        model.params[name][idx] = orig - eps
        l_neg, _ = model.forward(noisy, prev_f, act, t, cache=False)
        loss_neg = float(np.mean((l_neg - delta) ** 2))
        model.params[name][idx] = orig
        fd = (loss_pos - loss_neg) / (2.0 * eps)
        an = float(grads[name][idx])
        denom = max(1e-6, abs(fd) + abs(an))
        rel_err = abs(fd - an) / denom
        print(f"  Grad check [{name}{idx}]: analytical={an:.6e}, finite_diff={fd:.6e}, rel_err={rel_err:.2e}")


def train(cfg: WorldForgeConfig | None = None):
    if cfg is None:
        cfg = WorldForgeConfig()

    rng = np.random.default_rng(cfg.seed)
    np.random.seed(cfg.seed)

    data_path = PROJECT_ROOT / "dataset" / "warehouse_dataset.npz"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run dataset/generate_dataset.py first.")

    data = np.load(data_path)
    prev_train = (data["prev_frames_train"].astype(np.float32) / 127.5) - 1.0
    next_train = (data["next_frames_train"].astype(np.float32) / 127.5) - 1.0
    act_train = data["actions_train"].astype(np.int64)
    delta_train = next_train - prev_train

    prev_val = (data["prev_frames_val"].astype(np.float32) / 127.5) - 1.0
    next_val = (data["next_frames_val"].astype(np.float32) / 127.5) - 1.0
    act_val = data["actions_val"].astype(np.int64)
    delta_val = next_val - prev_val

    print(f"Loaded dataset: {len(act_train)} train | {len(act_val)} val transitions at {cfg.model_size}x{cfg.model_size}x{cfg.channels}")

    schedule = DiffusionSchedule(num_timesteps=cfg.num_timesteps, schedule=cfg.schedule)
    model = ActionConditionedDiTNumPy(
        image_size=cfg.model_size,
        channels=cfg.channels,
        patch_size=cfg.patch_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        mlp_ratio=cfg.mlp_ratio,
        num_actions=cfg.num_actions,
        seed=cfg.seed,
    )
    print(f"Initialized ActionConditionedDiTNumPy: {model.num_parameters():,} trainable parameters")
    verify_gradients(model)

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_psnr": [],
        "val_psnr": [],
        "lr": [],
    }

    best_val = float("inf")
    best_params = None
    t_start = time.time()
    n_train = len(act_train)
    steps_per_epoch = max(1, n_train // cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        perm = rng.permutation(n_train)
        ep_losses = []

        for s in range(steps_per_epoch):
            idx = perm[s * cfg.batch_size : (s + 1) * cfg.batch_size]
            pb = prev_train[idx]
            db = delta_train[idx]
            ab = act_train[idx]

            # Random diffusion timesteps
            tb = rng.integers(0, cfg.num_timesteps, size=len(idx), dtype=np.int64)
            noisy_db, _ = schedule.q_sample(db, tb)

            # Cosine LR schedule with short warmup
            warmup = max(1, int(0.05 * total_steps))
            if global_step < warmup:
                lr = cfg.learning_rate * (global_step + 1) / warmup
            else:
                prog = (global_step - warmup) / max(1, total_steps - warmup)
                lr = cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            loss, grads = model.loss_and_backward(noisy_db, pb, ab, tb, db)
            model.adamw_step(grads, lr=lr, weight_decay=cfg.weight_decay)
            ep_losses.append(loss)
            global_step += 1

        train_loss = float(np.mean(ep_losses))

        # Validation evaluation at fixed representative timesteps for clean tracking
        val_t = rng.integers(0, cfg.num_timesteps, size=len(act_val), dtype=np.int64)
        noisy_val, _ = schedule.q_sample(delta_val, val_t)
        pred_val, _ = model.forward(noisy_val, prev_val, act_val, val_t, cache=False)
        val_loss = float(np.mean((pred_val - delta_val) ** 2))

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_psnr"].append(psnr_from_mse(train_loss))
        history["val_psnr"].append(psnr_from_mse(val_loss))
        history["lr"].append(lr)

        if val_loss < best_val:
            best_val = val_loss
            best_params = {k: v.copy() for k, v in model.params.items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            elapsed = time.time() - t_start
            print(
                f"Epoch {epoch:02d}/{cfg.epochs} | "
                f"train_mse={train_loss:.5f} ({psnr_from_mse(train_loss):.2f} dB) | "
                f"val_mse={val_loss:.5f} ({psnr_from_mse(val_loss):.2f} dB) | "
                f"lr={lr:.5f} | {elapsed:.1f}s"
            )

    if best_params is not None:
        model.params = best_params

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "worldforge_dit_trained.npz"
    metadata = {
        "architecture": "ActionConditionedDiTNumPy",
        "num_parameters": model.num_parameters(),
        "num_timesteps": cfg.num_timesteps,
        "ddim_steps": cfg.ddim_steps,
        "schedule": cfg.schedule,
        "prediction_type": cfg.prediction_type,
        "actions": ACTIONS,
        "best_val_mse": round(best_val, 6),
        "best_val_psnr_db": round(psnr_from_mse(best_val), 3),
        "train_time_sec": round(time.time() - t_start, 2),
        "dataset": "warehouse_dataset.npz",
        "train_transitions": int(len(act_train)),
        "val_transitions": int(len(act_val)),
    }
    model.save_checkpoint(str(ckpt_path), metadata=metadata)

    with open(models_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "history": history}, f, indent=2)

    print(f"\nSaved best trained checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)")
    print(f"Best Val MSE: {best_val:.5f} | Best Val PSNR: {psnr_from_mse(best_val):.2f} dB")
    return metadata, history


if __name__ == "__main__":
    train()
