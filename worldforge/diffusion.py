"""Diffusion noise schedules, forward noising, and DDIM reverse sampling utilities."""

import numpy as np


class DiffusionSchedule:
    """Cosine or linear beta schedule for DDPM training and DDIM interactive rollout."""

    def __init__(self, num_timesteps: int = 100, schedule: str = "cosine"):
        self.num_timesteps = num_timesteps
        self.schedule = schedule

        if schedule == "cosine":
            s = 0.008
            steps = np.linspace(0, num_timesteps, num_timesteps + 1, dtype=np.float64)
            alphas_cumprod = np.cos(((steps / num_timesteps) + s) / (1.0 + s) * np.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = np.clip(betas, 1e-4, 0.999).astype(np.float32)
        else:
            self.betas = np.linspace(1e-4, 0.02, num_timesteps, dtype=np.float32)

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas).astype(np.float32)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod).astype(np.float32)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod).astype(np.float32)

    def q_sample(self, x0: np.ndarray, t: np.ndarray, noise: np.ndarray | None = None):
        """Forward diffusion process: x_t = sqrt(a_bar_t) * x0 + sqrt(1 - a_bar_t) * eps."""
        if noise is None:
            noise = np.random.randn(*x0.shape).astype(np.float32)
        a = self.sqrt_alphas_cumprod[t]
        b = self.sqrt_one_minus_alphas_cumprod[t]
        while a.ndim < x0.ndim:
            a = a[..., None]
            b = b[..., None]
        x_t = a * x0 + b * noise
        return x_t.astype(np.float32), noise

    def ddim_timesteps(self, num_steps: int = 10) -> np.ndarray:
        """Returns descending discrete timesteps for fast DDIM inference."""
        idx = np.linspace(0, self.num_timesteps - 1, num_steps, dtype=np.int32)
        return idx[::-1]

    def ddim_step_from_x0(
        self,
        x_t: np.ndarray,
        pred_x0: np.ndarray,
        t: int,
        t_prev: int,
        eta: float = 0.0,
    ) -> np.ndarray:
        """One deterministic (eta=0) or stochastic DDIM update using predicted clean x0."""
        a_t = float(self.alphas_cumprod[t])
        sqrt_a_t = float(np.sqrt(a_t))
        sqrt_1m_a_t = float(np.sqrt(max(1e-8, 1.0 - a_t)))

        eps = (x_t - sqrt_a_t * pred_x0) / sqrt_1m_a_t
        if t_prev < 0:
            return pred_x0.astype(np.float32)

        a_prev = float(self.alphas_cumprod[t_prev])
        sigma = eta * np.sqrt((1.0 - a_prev) / max(1e-8, 1.0 - a_t) * (1.0 - a_t / max(1e-8, a_prev)))
        dir_xt = np.sqrt(max(0.0, 1.0 - a_prev - sigma ** 2)) * eps
        noise = np.random.randn(*x_t.shape).astype(np.float32) if sigma > 0 else 0.0
        return (np.sqrt(a_prev) * pred_x0 + dir_xt + sigma * noise).astype(np.float32)
