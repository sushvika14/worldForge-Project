"""Pure-NumPy Action-Conditioned Diffusion Transformer (DiT) with exact analytical backprop.

Architecture mirrors DiT (Peebles & Xie, 2023) adapted for interactive world modeling:
- Inputs:
    noisy_delta_t : (B, H, W, C) noisy residual Δx_t = q_sample(x_{k+1} - x_k, t)
    prev_frame    : (B, H, W, C) conditioning previous frame x_k in [-1, 1]
    action_id     : (B,) discrete action index in [0, num_actions)
    timestep      : (B,) integer diffusion timestep in [0, num_timesteps)
- Patchification: patch_size x patch_size -> N = (H/P)*(W/P) spatial tokens
- Conditioning: c = SinusoidalMLP(t) + ActionEmbed(action_id)
- Blocks: N DiT blocks using AdaLN-Zero modulation (shift, scale, gate for MHSA & MLP)
- Output: predicted clean residual Δx_0 of shape (B, H, W, C), so x_{k+1} = clip(x_k + Δx_0, -1, 1)
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray, grad_out: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    th = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    dg = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th ** 2) * du
    return grad_out * dg


def _silu(x: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return x * sig


def _silu_grad(x: np.ndarray, grad_out: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return grad_out * (sig * (1.0 + x * (1.0 - sig)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xs = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xs)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _layernorm_fwd(x: np.ndarray, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    return x_hat, inv_std


def _layernorm_bwd(grad_x_hat: np.ndarray, x_hat: np.ndarray, inv_std: np.ndarray) -> np.ndarray:
    d = x_hat.shape[-1]
    mean_g = grad_x_hat.mean(axis=-1, keepdims=True)
    mean_gx = (grad_x_hat * x_hat).mean(axis=-1, keepdims=True)
    return inv_std * (grad_x_hat - mean_g - x_hat * mean_gx)


def sinusoidal_timestep_embedding(t: np.ndarray, dim: int) -> np.ndarray:
    """Computes (B, dim) sinusoidal embeddings for integer timesteps t."""
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / max(1, half - 1))
    args = t[:, None].astype(np.float32) * freqs[None, :]
    emb = np.concatenate([np.sin(args), np.cos(args)], axis=-1)
    if emb.shape[-1] < dim:
        emb = np.pad(emb, ((0, 0), (0, dim - emb.shape[-1])))
    return emb.astype(np.float32)


def patchify(images: np.ndarray, patch_size: int) -> np.ndarray:
    """Converts (B, H, W, C) -> (B, N, P*P*C)."""
    B, H, W, C = images.shape
    p = patch_size
    nh, nw = H // p, W // p
    x = images.reshape(B, nh, p, nw, p, C).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(B, nh * nw, p * p * C)


def unpatchify(patches: np.ndarray, height: int, width: int, channels: int, patch_size: int) -> np.ndarray:
    """Converts (B, N, P*P*C) -> (B, H, W, C)."""
    B = patches.shape[0]
    p = patch_size
    nh, nw = height // p, width // p
    x = patches.reshape(B, nh, nw, p, p, channels).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(B, height, width, channels)


class ActionConditionedDiTNumPy:
    """Trainable Action-Conditioned Diffusion Transformer in pure NumPy."""

    def __init__(
        self,
        image_size: int = 32,
        channels: int = 3,
        patch_size: int = 4,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        mlp_ratio: int = 2,
        num_actions: int = 7,
        seed: int = 42,
    ):
        assert image_size % patch_size == 0
        assert d_model % num_heads == 0

        self.image_size = image_size
        self.channels = channels
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.num_layers = num_layers
        self.mlp_dim = d_model * mlp_ratio
        self.num_actions = num_actions

        self.grid = image_size // patch_size
        self.num_tokens = self.grid * self.grid
        self.patch_dim = patch_size * patch_size * channels
        self.in_patch_dim = self.patch_dim * 2  # [noisy_delta_t, prev_frame]

        rng = np.random.default_rng(seed)

        def rand_lin(in_d: int, out_d: int, scale: float | None = None) -> np.ndarray:
            s = scale if scale is not None else math.sqrt(2.0 / (in_d + out_d))
            return (rng.standard_normal((in_d, out_d)) * s).astype(np.float32)

        self.params: Dict[str, np.ndarray] = {
            # Patch & positional embeddings
            "W_patch": rand_lin(self.in_patch_dim, d_model),
            "b_patch": np.zeros(d_model, dtype=np.float32),
            "pos_emb": (rng.standard_normal((1, self.num_tokens, d_model)) * 0.02).astype(np.float32),

            # Conditioning embeddings (action + timestep MLP)
            "action_emb": (rng.standard_normal((num_actions, d_model)) * 0.05).astype(np.float32),
            "W_t1": rand_lin(d_model, d_model),
            "b_t1": np.zeros(d_model, dtype=np.float32),
            "W_t2": rand_lin(d_model, d_model),
            "b_t2": np.zeros(d_model, dtype=np.float32),

            # Final prediction head (outputs clean residual Δx_0 patches)
            "W_out": rand_lin(d_model, self.patch_dim, scale=0.02),
            "b_out": np.zeros(self.patch_dim, dtype=np.float32),
        }

        for i in range(num_layers):
            p = f"b{i}_"
            self.params[p + "W_ada"] = rand_lin(d_model, 6 * d_model, scale=0.02)
            self.params[p + "b_ada"] = np.zeros(6 * d_model, dtype=np.float32)
            self.params[p + "W_qkv"] = rand_lin(d_model, 3 * d_model)
            self.params[p + "b_qkv"] = np.zeros(3 * d_model, dtype=np.float32)
            self.params[p + "W_proj"] = rand_lin(d_model, d_model)
            self.params[p + "b_proj"] = np.zeros(d_model, dtype=np.float32)
            self.params[p + "W_fc1"] = rand_lin(d_model, self.mlp_dim)
            self.params[p + "b_fc1"] = np.zeros(self.mlp_dim, dtype=np.float32)
            self.params[p + "W_fc2"] = rand_lin(self.mlp_dim, d_model)
            self.params[p + "b_fc2"] = np.zeros(d_model, dtype=np.float32)

        # AdamW state
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_step = 0

    def num_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(
        self,
        noisy_delta: np.ndarray,
        prev_frame: np.ndarray,
        action_id: np.ndarray,
        timestep: np.ndarray,
        cache: bool = False,
    ) -> Tuple[np.ndarray, dict | None]:
        """Forward pass returning predicted clean residual Δx_0 (B, H, W, C)."""
        B = noisy_delta.shape[0]
        p_noisy = patchify(noisy_delta, self.patch_size)
        p_prev = patchify(prev_frame, self.patch_size)
        p_in = np.concatenate([p_noisy, p_prev], axis=-1)  # (B, N, 2*patch_dim)

        x = p_in @ self.params["W_patch"] + self.params["b_patch"] + self.params["pos_emb"]

        # Timestep + Action conditioning
        t_sin = sinusoidal_timestep_embedding(timestep, self.d_model)
        t_h1 = t_sin @ self.params["W_t1"] + self.params["b_t1"]
        t_act = _silu(t_h1)
        t_emb = t_act @ self.params["W_t2"] + self.params["b_t2"]
        a_emb = self.params["action_emb"][action_id]
        cond = t_emb + a_emb  # (B, D)
        cond_act = _silu(cond)

        block_caches = []
        for i in range(self.num_layers):
            pr = f"b{i}_"
            ada = cond_act @ self.params[pr + "W_ada"] + self.params[pr + "b_ada"]  # (B, 6D)
            shift1, scale1, gate1, shift2, scale2, gate2 = np.split(ada, 6, axis=-1)
            shift1, scale1, gate1 = shift1[:, None, :], scale1[:, None, :], gate1[:, None, :]
            shift2, scale2, gate2 = shift2[:, None, :], scale2[:, None, :], gate2[:, None, :]

            # Norm 1 + AdaLN modulation
            xh1, inv1 = _layernorm_fwd(x)
            xm1 = xh1 * (1.0 + scale1) + shift1

            # Multi-Head Self-Attention
            qkv = xm1 @ self.params[pr + "W_qkv"] + self.params[pr + "b_qkv"]
            q, k, v = np.split(qkv, 3, axis=-1)
            N, D = x.shape[1], x.shape[2]
            H, Dh = self.num_heads, self.d_head
            q = q.reshape(B, N, H, Dh).transpose(0, 2, 1, 3)  # (B, H, N, Dh)
            k = k.reshape(B, N, H, Dh).transpose(0, 2, 1, 3)
            v = v.reshape(B, N, H, Dh).transpose(0, 2, 1, 3)

            scale_attn = 1.0 / math.sqrt(Dh)
            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale_attn
            attn = _softmax(scores, axis=-1)
            ctx = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(B, N, D)
            attn_out = ctx @ self.params[pr + "W_proj"] + self.params[pr + "b_proj"]
            x_after_attn = x + gate1 * attn_out

            # Norm 2 + AdaLN modulation + GELU MLP
            xh2, inv2 = _layernorm_fwd(x_after_attn)
            xm2 = xh2 * (1.0 + scale2) + shift2
            h1 = xm2 @ self.params[pr + "W_fc1"] + self.params[pr + "b_fc1"]
            h1_gelu = _gelu(h1)
            mlp_out = h1_gelu @ self.params[pr + "W_fc2"] + self.params[pr + "b_fc2"]
            x = x_after_attn + gate2 * mlp_out

            if cache:
                block_caches.append({
                    "xh1": xh1, "inv1": inv1, "xm1": xm1,
                    "shift1": shift1, "scale1": scale1, "gate1": gate1,
                    "q": q, "k": k, "v": v, "attn": attn, "ctx": ctx, "attn_out": attn_out,
                    "xh2": xh2, "inv2": inv2, "xm2": xm2,
                    "shift2": shift2, "scale2": scale2, "gate2": gate2,
                    "h1": h1, "h1_gelu": h1_gelu, "mlp_out": mlp_out,
                })

        # Final LayerNorm + linear unpatchify head
        xf, invf = _layernorm_fwd(x)
        pred_patches = xf @ self.params["W_out"] + self.params["b_out"]
        pred_delta = unpatchify(pred_patches, self.image_size, self.image_size, self.channels, self.patch_size)

        if not cache:
            return pred_delta, None

        fwd_cache = {
            "p_in": p_in,
            "t_sin": t_sin,
            "t_h1": t_h1,
            "t_act": t_act,
            "cond": cond,
            "cond_act": cond_act,
            "action_id": action_id,
            "blocks": block_caches,
            "xf": xf,
            "invf": invf,
        }
        return pred_delta, fwd_cache

    def loss_and_backward(
        self,
        noisy_delta: np.ndarray,
        prev_frame: np.ndarray,
        action_id: np.ndarray,
        timestep: np.ndarray,
        target_delta: np.ndarray,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Computes MSE loss between predicted & true Δx_0 and exact parameter gradients."""
        pred_delta, fc = self.forward(noisy_delta, prev_frame, action_id, timestep, cache=True)
        diff = pred_delta - target_delta
        loss = float(np.mean(diff ** 2))
        grad_pred = (2.0 / diff.size) * diff

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        B = noisy_delta.shape[0]
        N = self.num_tokens
        D = self.d_model
        H, Dh = self.num_heads, self.d_head

        g_patches = patchify(grad_pred, self.patch_size)  # (B, N, patch_dim)
        grads["W_out"] = np.einsum("bnd,bnp->dp", fc["xf"], g_patches)
        grads["b_out"] = g_patches.sum(axis=(0, 1))
        g_xf = g_patches @ self.params["W_out"].T
        g_x = _layernorm_bwd(g_xf, fc["xf"], fc["invf"])

        g_cond_act = np.zeros((B, D), dtype=np.float32)

        for i in reversed(range(self.num_layers)):
            pr = f"b{i}_"
            bc = fc["blocks"][i]

            # MLP residual branch
            g_gate2 = (g_x * bc["mlp_out"]).sum(axis=1)  # (B, D)
            g_mlp_out = g_x * bc["gate2"]
            grads[pr + "W_fc2"] = np.einsum("bnm,bnd->md", bc["h1_gelu"], g_mlp_out)
            grads[pr + "b_fc2"] = g_mlp_out.sum(axis=(0, 1))
            g_h1_gelu = g_mlp_out @ self.params[pr + "W_fc2"].T
            g_h1 = _gelu_grad(bc["h1"], g_h1_gelu)
            grads[pr + "W_fc1"] = np.einsum("bnd,bnm->dm", bc["xm2"], g_h1)
            grads[pr + "b_fc1"] = g_h1.sum(axis=(0, 1))
            g_xm2 = g_h1 @ self.params[pr + "W_fc1"].T

            g_shift2 = g_xm2.sum(axis=1)
            g_scale2 = (g_xm2 * bc["xh2"]).sum(axis=1)
            g_xh2 = g_xm2 * (1.0 + bc["scale2"])
            g_x_after_attn = g_x + _layernorm_bwd(g_xh2, bc["xh2"], bc["inv2"])

            # Attention residual branch
            g_gate1 = (g_x_after_attn * bc["attn_out"]).sum(axis=1)
            g_attn_out = g_x_after_attn * bc["gate1"]
            grads[pr + "W_proj"] = np.einsum("bnd,bne->de", bc["ctx"], g_attn_out)
            grads[pr + "b_proj"] = g_attn_out.sum(axis=(0, 1))
            g_ctx = g_attn_out @ self.params[pr + "W_proj"].T

            g_ctx_h = g_ctx.reshape(B, N, H, Dh).transpose(0, 2, 1, 3)  # (B, H, N, Dh)
            g_v = np.matmul(bc["attn"].transpose(0, 1, 3, 2), g_ctx_h)
            g_attn = np.matmul(g_ctx_h, bc["v"].transpose(0, 1, 3, 2))
            # Softmax backward
            dot = (g_attn * bc["attn"]).sum(axis=-1, keepdims=True)
            g_scores = bc["attn"] * (g_attn - dot) * (1.0 / math.sqrt(Dh))

            g_q = np.matmul(g_scores, bc["k"])
            g_k = np.matmul(g_scores.transpose(0, 1, 3, 2), bc["q"])

            g_q = g_q.transpose(0, 2, 1, 3).reshape(B, N, D)
            g_k = g_k.transpose(0, 2, 1, 3).reshape(B, N, D)
            g_v = g_v.transpose(0, 2, 1, 3).reshape(B, N, D)
            g_qkv = np.concatenate([g_q, g_k, g_v], axis=-1)

            grads[pr + "W_qkv"] = np.einsum("bnd,bne->de", bc["xm1"], g_qkv)
            grads[pr + "b_qkv"] = g_qkv.sum(axis=(0, 1))
            g_xm1 = g_qkv @ self.params[pr + "W_qkv"].T

            g_shift1 = g_xm1.sum(axis=1)
            g_scale1 = (g_xm1 * bc["xh1"]).sum(axis=1)
            g_xh1 = g_xm1 * (1.0 + bc["scale1"])
            g_x = g_x_after_attn + _layernorm_bwd(g_xh1, bc["xh1"], bc["inv1"])

            g_ada = np.concatenate([g_shift1, g_scale1, g_gate1, g_shift2, g_scale2, g_gate2], axis=-1)
            grads[pr + "W_ada"] = fc["cond_act"].T @ g_ada
            grads[pr + "b_ada"] = g_ada.sum(axis=0)
            g_cond_act += g_ada @ self.params[pr + "W_ada"].T

        # Conditioning backprop
        g_cond = _silu_grad(fc["cond"], g_cond_act)
        np.add.at(grads["action_emb"], fc["action_id"], g_cond)

        grads["W_t2"] = fc["t_act"].T @ g_cond
        grads["b_t2"] = g_cond.sum(axis=0)
        g_t_act = g_cond @ self.params["W_t2"].T
        g_t_h1 = _silu_grad(fc["t_h1"], g_t_act)
        grads["W_t1"] = fc["t_sin"].T @ g_t_h1
        grads["b_t1"] = g_t_h1.sum(axis=0)

        # Patch embedding backprop
        grads["pos_emb"] = g_x.sum(axis=0, keepdims=True)
        grads["W_patch"] = np.einsum("bni,bnd->id", fc["p_in"], g_x)
        grads["b_patch"] = g_x.sum(axis=(0, 1))

        return loss, grads

    def adamw_step(
        self,
        grads: Dict[str, np.ndarray],
        lr: float,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float = 1.0,
    ):
        # Global gradient clipping for stable Transformer training
        sq_sum = sum(float(np.sum(g ** 2)) for g in grads.values())
        norm = math.sqrt(sq_sum)
        scale = min(1.0, clip_norm / (norm + 1e-12))

        self._adam_step += 1
        t = self._adam_step
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t

        for k in self.params:
            g = grads[k] * scale
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g ** 2)
            m_hat = self._m[k] / bc1
            v_hat = self._v[k] / bc2
            # Decoupled weight decay on 2D matrices only
            if self.params[k].ndim == 2:
                self.params[k] -= lr * weight_decay * self.params[k]
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def save_checkpoint(self, path: str, metadata: dict | None = None):
        meta_json = ""
        if metadata is not None:
            import json
            meta_json = json.dumps(metadata)
        payload = {
            "meta_json": np.array(meta_json),
            "image_size": np.array(self.image_size),
            "channels": np.array(self.channels),
            "patch_size": np.array(self.patch_size),
            "d_model": np.array(self.d_model),
            "num_heads": np.array(self.num_heads),
            "num_layers": np.array(self.num_layers),
            "mlp_ratio": np.array(self.mlp_dim // self.d_model),
            "num_actions": np.array(self.num_actions),
        }
        for k, v in self.params.items():
            payload[f"param__{k}"] = v
        np.savez_compressed(path, **payload)

    @classmethod
    def load_checkpoint(cls, path: str) -> Tuple["ActionConditionedDiTNumPy", dict]:
        import json
        data = np.load(path, allow_pickle=False)
        model = cls(
            image_size=int(data["image_size"]),
            channels=int(data["channels"]),
            patch_size=int(data["patch_size"]),
            d_model=int(data["d_model"]),
            num_heads=int(data["num_heads"]),
            num_layers=int(data["num_layers"]),
            mlp_ratio=int(data["mlp_ratio"]),
            num_actions=int(data["num_actions"]),
        )
        for k in model.params:
            model.params[k] = data[f"param__{k}"].astype(np.float32)
        meta_raw = str(data["meta_json"])
        meta = json.loads(meta_raw) if meta_raw else {}
        return model, meta
