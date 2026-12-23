"""GPU-ready PyTorch training script for WorldForge Action-Conditioned DiT.

Usage (on Colab / CUDA machine with torch installed):
    python train_pytorch.py --epochs 80 --batch-size 64 --d-model 128 --layers 4
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import WorldForgeConfig
from worldforge.dit_pytorch import ActionConditionedDiT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="dataset/warehouse_dataset.npz")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--out", type=str, default="models/worldforge_dit_pytorch.pt")
    args = parser.parse_args()

    cfg = WorldForgeConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PyTorch ActionConditionedDiT on {device}")

    data = np.load(args.data)
    prev_t = torch.from_numpy((data["prev_frames_train"].astype(np.float32) / 127.5) - 1.0).permute(0, 3, 1, 2)
    next_t = torch.from_numpy((data["next_frames_train"].astype(np.float32) / 127.5) - 1.0).permute(0, 3, 1, 2)
    act_t = torch.from_numpy(data["actions_train"].astype(np.int64))
    delta_t = next_t - prev_t

    ds = TensorDataset(prev_t, delta_t, act_t)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    # Cosine alpha_cumprod schedule
    s = 0.008
    steps = torch.linspace(0, cfg.num_timesteps, cfg.num_timesteps + 1, dtype=torch.float64)
    ac = torch.cos(((steps / cfg.num_timesteps) + s) / (1.0 + s) * np.pi * 0.5) ** 2
    ac = (ac / ac[0]).float().to(device)

    model = ActionConditionedDiT(
        image_size=cfg.model_size,
        channels=cfg.channels,
        patch_size=cfg.patch_size,
        d_model=args.d_model,
        num_heads=args.heads,
        num_layers=args.layers,
        num_actions=cfg.num_actions,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for pb, db, ab in dl:
            pb, db, ab = pb.to(device), db.to(device), ab.to(device)
            t = torch.randint(0, cfg.num_timesteps, (pb.size(0),), device=device)
            noise = torch.randn_like(db)
            a_bar = ac[t][:, None, None, None]
            noisy = torch.sqrt(a_bar) * db + torch.sqrt(1.0 - a_bar) * noise
            pred = model(noisy, pb, ab, t)
            loss = F.mse_loss(pred, db)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"Epoch {ep:03d}/{args.epochs} | MSE={np.mean(losses):.5f} | lr={sched.get_last_lr()[0]:.6f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": vars(args)}, args.out)
    print(f"Saved PyTorch checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
