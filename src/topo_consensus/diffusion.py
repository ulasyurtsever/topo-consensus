"""Conditional Gaussian diffusion over binary masks.

A mask m in {0, 1} is mapped to y0 = 2m - 1. The forward process is
y_t = sqrt(abar_t) y0 + sqrt(1 - abar_t) eps with the cosine schedule of
Nichol and Dhariwal (2021). The network predicts the logits of the clean mask
and is trained with binary cross-entropy. Sampling uses ancestral steps
q(y_s | y_t, y0_hat) on a respaced sequence of time steps.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

T_DEFAULT = 1000


def cosine_alpha_bar(T: int = T_DEFAULT, s: float = 0.008) -> torch.Tensor:
    """abar_t for t = 0, ..., T, with abar_0 = 1 and beta_t clipped at 0.999."""
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    beta = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - beta, 0)])


def add_noise(y0: torch.Tensor, t: torch.Tensor, abar: torch.Tensor, eps: torch.Tensor | None = None) -> torch.Tensor:
    a = abar.to(y0.device)[t].float().view(-1, *([1] * (y0.dim() - 1)))
    if eps is None:
        eps = torch.randn_like(y0)
    return a.sqrt() * y0 + (1 - a).sqrt() * eps


def training_loss(model, image: torch.Tensor, mask: torch.Tensor, abar: torch.Tensor,
                  T: int = T_DEFAULT) -> torch.Tensor:
    """Binary cross-entropy of the clean-mask logits at a uniformly drawn time step.

    image: (B, 3, H, W) in [-1, 1]; mask: (B, 1, H, W) in {0, 1}.
    """
    t = torch.randint(1, T + 1, (image.shape[0],), device=image.device)
    y_t = add_noise(2 * mask - 1, t, abar)
    logit = model(image, y_t, t.float() / T)
    return F.binary_cross_entropy_with_logits(logit.float(), mask)


def timestep_sequence(num_steps: int, T: int = T_DEFAULT) -> list[int]:
    """Decreasing integer time steps from T to 1 of length `num_steps`."""
    ts = np.unique(np.round(np.linspace(1, T, num_steps)).astype(int))[::-1]
    if len(ts) != num_steps:
        raise ValueError("too many steps for T")
    return [int(x) for x in ts]


def reverse_step(model, image, y_t, t: int, s: int, abar, generator, T: int = T_DEFAULT, amp: bool = True):
    """Ancestral step from t to s. Returns (y_s, p) with p the clean-mask probability.

    For s = 0 the step returns the prediction of the clean mask itself.
    """
    times = torch.full((y_t.shape[0],), t / T, device=y_t.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and y_t.is_cuda):
        logit = model(image, y_t, times)
    p = torch.sigmoid(logit.float())
    y0 = 2 * p - 1
    if s == 0:
        return y0, p
    ab_t, ab_s = float(abar[t]), float(abar[s])
    a_ts = ab_t / ab_s
    b_ts = 1 - a_ts
    mean = (math.sqrt(ab_s) * b_ts / (1 - ab_t)) * y0 + (math.sqrt(a_ts) * (1 - ab_s) / (1 - ab_t)) * y_t
    var = b_ts * (1 - ab_s) / (1 - ab_t)
    z = torch.randn(y_t.shape, generator=generator, device=y_t.device)
    return mean + math.sqrt(var) * z, p


@torch.no_grad()
def sample(model, image: torch.Tensor, num_samples: int, num_steps: int, abar: torch.Tensor,
           generator: torch.Generator, T: int = T_DEFAULT, amp: bool = True) -> torch.Tensor:
    """Independent samples for one image.

    image: (3, H, W) or (1, 3, H, W) with H and W multiples of 8.
    Returns the clean-mask probabilities of the last step, shape (num_samples, H, W).
    """
    if image.dim() == 3:
        image = image[None]
    g = image.expand(num_samples, -1, -1, -1)
    H, W = g.shape[-2:]
    y = torch.randn((num_samples, 1, H, W), generator=generator, device=g.device)
    ts = timestep_sequence(num_steps, T)
    p = None
    for k, t in enumerate(ts):
        s = ts[k + 1] if k + 1 < len(ts) else 0
        y, p = reverse_step(model, g, y, t, s, abar, generator, T, amp)
    return p[:, 0]
