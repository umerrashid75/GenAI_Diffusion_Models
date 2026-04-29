"""
Gradio app — DDPM image generator.

Loads the trained U-Net checkpoint and runs the reverse diffusion process,
returning the final image plus a grid of intermediate denoising steps.
"""
import math
import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Model (must mirror the notebook architecture)
# ---------------------------------------------------------------------------
IMG_SIZE = 64
CHANNELS = 3
T = 300
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = Path("checkpoints/ddpm_unet.pt")


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device).float() / half
    )
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim * 4), nn.SiLU(), nn.Linear(t_dim * 4, t_dim)
        )
        self.in_conv = nn.Conv2d(CHANNELS, 64, 3, padding=1)

        self.d1 = ResBlock(64, 64, t_dim)
        self.d2 = ResBlock(64, 128, t_dim)
        self.d3 = ResBlock(128, 256, t_dim)

        self.mid = ResBlock(256, 256, t_dim)

        self.u3 = ResBlock(256 + 256, 128, t_dim)
        self.u2 = ResBlock(128 + 128, 64, t_dim)
        self.u1 = ResBlock(64 + 64, 64, t_dim)

        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, CHANNELS, 3, padding=1)
        )

    def forward(self, x, t):
        t_emb = self.t_mlp(sinusoidal_embedding(t, self.t_dim))
        h0 = self.in_conv(x)
        h1 = self.d1(h0, t_emb)
        h2 = self.d2(F.avg_pool2d(h1, 2), t_emb)
        h3 = self.d3(F.avg_pool2d(h2, 2), t_emb)
        m = self.mid(h3, t_emb)
        u3 = self.u3(torch.cat([m, h3], dim=1), t_emb)
        u3 = F.interpolate(u3, scale_factor=2, mode="nearest")
        u2 = self.u2(torch.cat([u3, h2], dim=1), t_emb)
        u2 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.u1(torch.cat([u2, h1], dim=1), t_emb)
        return self.out_conv(u1)


# ---------------------------------------------------------------------------
# Diffusion schedule
# ---------------------------------------------------------------------------
betas = torch.linspace(1e-4, 0.02, T).to(DEVICE)
alphas = 1.0 - betas
alphas_cum = torch.cumprod(alphas, dim=0)


@torch.no_grad()
def sample(model, n_intermediate=5):
    model.eval()
    x = torch.randn(1, CHANNELS, IMG_SIZE, IMG_SIZE, device=DEVICE)
    snapshots = []
    snap_steps = np.linspace(T - 1, 0, n_intermediate, dtype=int).tolist()
    for i in reversed(range(T)):
        t = torch.full((1,), i, device=DEVICE, dtype=torch.long)
        eps = model(x, t)
        a = alphas[i]
        a_cum = alphas_cum[i]
        coef = (1 - a) / torch.sqrt(1 - a_cum)
        x = (1 / torch.sqrt(a)) * (x - coef * eps)
        if i > 0:
            x = x + torch.sqrt(betas[i]) * torch.randn_like(x)
        if i in snap_steps:
            snapshots.append(_to_image(x))
    return _to_image(x), snapshots


def _to_image(x):
    img = x[0].clamp(-1, 1).cpu().numpy()
    img = ((img + 1) * 127.5).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(img)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
model = UNet().to(DEVICE)
if CKPT_PATH.exists():
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    print(f"Loaded checkpoint from {CKPT_PATH}")
else:
    print(f"WARNING: {CKPT_PATH} not found — using untrained weights (noise out).")


def generate(seed: int):
    torch.manual_seed(int(seed))
    final, intermediates = sample(model)
    return final, intermediates


with gr.Blocks(title="DDPM Image Generator") as demo:
    gr.Markdown("# DDPM — Image Generation from Pure Noise")
    gr.Markdown(
        "Click **Generate** to sample a fresh image. "
        "The gallery shows intermediate denoising snapshots."
    )
    with gr.Row():
        seed = gr.Number(value=42, label="Random Seed", precision=0)
        btn = gr.Button("Generate", variant="primary")
    with gr.Row():
        out = gr.Image(label="Final Image", type="pil")
        gallery = gr.Gallery(label="Denoising Steps", columns=5)
    btn.click(generate, inputs=seed, outputs=[out, gallery])


if __name__ == "__main__":
    demo.launch()
