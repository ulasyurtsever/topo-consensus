"""U-Net with a time embedding.

The network receives an RGB image in [-1, 1] and a one-channel noisy mask and
returns per-pixel logits of the clean mask. As a deterministic segmentation
network the noisy-mask input and the time are set to zero. Spatial sizes must
be multiples of 8.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of continuous times t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, base: int = 32, image_channels: int = 3, time_dim: int = 128):
        super().__init__()
        c = base
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, 4 * time_dim), nn.SiLU(), nn.Linear(4 * time_dim, time_dim))
        self.stem = nn.Conv2d(image_channels + 1, c, 3, padding=1)
        self.enc1, self.enc2 = ResBlock(c, c, time_dim), ResBlock(c, 2 * c, time_dim)
        self.enc3, self.enc4 = ResBlock(2 * c, 4 * c, time_dim), ResBlock(4 * c, 8 * c, time_dim)
        self.mid = ResBlock(8 * c, 8 * c, time_dim)
        self.dec3 = ResBlock(8 * c + 4 * c, 4 * c, time_dim)
        self.dec2 = ResBlock(4 * c + 2 * c, 2 * c, time_dim)
        self.dec1 = ResBlock(2 * c + c, c, time_dim)
        self.head = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, image: torch.Tensor, noisy_mask: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(time_embedding(t, self.time_dim))
        x = self.stem(torch.cat([image, noisy_mask], dim=1))
        a = self.enc1(x, emb)
        b = self.enc2(F.avg_pool2d(a, 2), emb)
        c = self.enc3(F.avg_pool2d(b, 2), emb)
        d = self.mid(self.enc4(F.avg_pool2d(c, 2), emb), emb)
        u = self.dec3(torch.cat([F.interpolate(d, scale_factor=2, mode="nearest"), c], 1), emb)
        u = self.dec2(torch.cat([F.interpolate(u, scale_factor=2, mode="nearest"), b], 1), emb)
        u = self.dec1(torch.cat([F.interpolate(u, scale_factor=2, mode="nearest"), a], 1), emb)
        return self.head(u)

    def deterministic(self, image: torch.Tensor) -> torch.Tensor:
        """Logits with the noisy-mask input and the time set to zero."""
        zero = torch.zeros((image.shape[0], 1, *image.shape[-2:]), device=image.device, dtype=image.dtype)
        return self(image, zero, torch.zeros(image.shape[0], device=image.device))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
