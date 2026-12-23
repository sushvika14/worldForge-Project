"""Autoregressive DDIM rollout engine for WorldForge."""

from __future__ import annotations
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np

from config import ACTION_TO_ID
from worldforge.diffusion import DiffusionSchedule
from worldforge.dit_numpy import ActionConditionedDiTNumPy


def to_model_tensor(img_rgb_u8: np.ndarray, size: int) -> np.ndarray:
    """Converts RGB uint8 image (H, W, 3) to float32 (size, size, 3) in [-1, 1]."""
    if img_rgb_u8.shape[0] != size or img_rgb_u8.shape[1] != size:
        img = cv2.resize(img_rgb_u8, (size, size), interpolation=cv2.INTER_AREA)
    else:
        img = img_rgb_u8
    return (img.astype(np.float32) / 127.5) - 1.0


def from_model_tensor(img_f32: np.ndarray, out_size: int | None = None) -> np.ndarray:
    """Converts float32 [-1, 1] frame to RGB uint8, optionally upscaled cleanly."""
    u8 = np.clip((img_f32 + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    if out_size is not None and (u8.shape[0] != out_size or u8.shape[1] != out_size):
        u8 = cv2.resize(u8, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    return u8


class WorldForgeRolloutEngine:
    """Loads a trained Action-Conditioned DiT checkpoint and generates next frames interactively."""

    def __init__(self, checkpoint_path: str | Path, ddim_steps: int = 8):
        self.checkpoint_path = Path(checkpoint_path)
        self.model, self.metadata = ActionConditionedDiTNumPy.load_checkpoint(str(self.checkpoint_path))
        num_timesteps = int(self.metadata.get("num_timesteps", 100))
        schedule = str(self.metadata.get("schedule", "cosine"))
        self.schedule = DiffusionSchedule(num_timesteps=num_timesteps, schedule=schedule)
        self.ddim_steps = ddim_steps

    def predict_next_frame(
        self,
        prev_frame_f32: np.ndarray,
        action_name: str,
        ddim_steps: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Runs DDIM reverse diffusion conditioned on (prev_frame, action) to generate next frame.

        Returns:
            (next_frame_f32, predicted_delta_f32)
        """
        steps = ddim_steps or self.ddim_steps
        act_id = int(ACTION_TO_ID.get(action_name, 0))
        a_batch = np.array([act_id], dtype=np.int64)
        prev_batch = prev_frame_f32[None, ...]

        if rng is None:
            x_t = np.random.randn(1, *prev_frame_f32.shape).astype(np.float32) * 0.5
        else:
            x_t = rng.standard_normal((1, *prev_frame_f32.shape)).astype(np.float32) * 0.5

        timesteps = self.schedule.ddim_timesteps(steps)
        pred_delta = np.zeros_like(x_t)

        for idx, t in enumerate(timesteps):
            t_batch = np.array([int(t)], dtype=np.int64)
            pred_delta, _ = self.model.forward(x_t, prev_batch, a_batch, t_batch, cache=False)
            pred_delta = np.clip(pred_delta, -2.0, 2.0)
            t_prev = int(timesteps[idx + 1]) if idx + 1 < len(timesteps) else -1
            x_t = self.schedule.ddim_step_from_x0(x_t, pred_delta, int(t), t_prev, eta=0.0)

        next_frame = np.clip(prev_frame_f32 + pred_delta[0], -1.0, 1.0)
        return next_frame.astype(np.float32), pred_delta[0].astype(np.float32)
