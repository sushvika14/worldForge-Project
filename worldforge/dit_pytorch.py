"""Production PyTorch Action-Conditioned Diffusion Transformer (DiT) for GPU scaling.

This mirrors `dit_numpy.py` using PyTorch modules so you can train at higher resolutions
(e.g. 64x64 / 128x128 or latent VAE tokens) on Google Colab / A100 / H100 GPUs.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half - 1)
    )
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


class AdaLNZeroDiTBlock(nn.Module):
    """Transformer block with Adaptive LayerNorm-Zero action + timestep conditioning."""

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, d_model),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x_norm1 = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.attn(x_norm1, x_norm1, x_norm1, need_weights=False)
        x = x + gate1.unsqueeze(1) * attn_out

        x_norm2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.mlp(x_norm2)
        return x


class ActionConditionedDiT(nn.Module):
    """PyTorch Action-Conditioned DiT predicting clean residual Δx_0 = x_{k+1} - x_k."""

    def __init__(
        self,
        image_size: int = 32,
        channels: int = 3,
        patch_size: int = 4,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        mlp_ratio: int = 2,
        num_actions: int = 7,
    ):
        super().__init__()
        assert image_size % patch_size == 0
        self.image_size = image_size
        self.channels = channels
        self.patch_size = patch_size
        self.d_model = d_model
        self.grid = image_size // patch_size
        self.num_tokens = self.grid * self.grid
        self.patch_dim = patch_size * patch_size * channels

        # Takes concatenated [noisy_delta_t, prev_frame] channels
        self.patch_embed = nn.Conv2d(channels * 2, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)

        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.action_emb = nn.Embedding(num_actions, d_model)

        self.blocks = nn.ModuleList([
            AdaLNZeroDiTBlock(d_model, num_heads, mlp_ratio) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_proj = nn.Linear(d_model, self.patch_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        p = self.patch_size
        h = w = self.grid
        x = x.reshape(b, h, w, p, p, self.channels)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(b, self.channels, h * p, w * p)

    def forward(
        self,
        noisy_delta: torch.Tensor,
        prev_frame: torch.Tensor,
        action_id: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        # Inputs: (B, C, H, W)
        x_in = torch.cat([noisy_delta, prev_frame], dim=1)
        tokens = self.patch_embed(x_in).flatten(2).transpose(1, 2) + self.pos_emb
        cond = self.time_mlp(sinusoidal_timestep_embedding(timestep, self.d_model)) + self.action_emb(action_id)
        for block in self.blocks:
            tokens = block(tokens, cond)
        out = self.final_proj(self.final_norm(tokens))
        return self.unpatchify(out)
