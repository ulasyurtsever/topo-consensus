"""Training of the conditional diffusion model and of deterministic ensemble members.

Both use the same U-Net, patch sampler, optimiser and schedule. The learning
rate rises linearly during warm-up and then follows a cosine decay to a fixed
fraction of its peak. An exponential moving average (EMA) of the weights is
kept, and the EMA weights of the last step are used for inference.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import diffusion as dfn
from .config import TrainingConfig
from .data import PatchSampler, load_sample, read_split
from .model import UNet, parameter_count


def learning_rate(step: int, cfg: TrainingConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    floor = cfg.final_lr_fraction
    return cfg.learning_rate * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def deterministic_loss(model, image, mask) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(model.deterministic(image).float(), mask)


def loss_fn(model, image, mask, abar, deterministic: bool, T: int) -> torch.Tensor:
    if deterministic:
        return deterministic_loss(model, image, mask)
    return dfn.training_loss(model, image, mask, abar, T)


@torch.no_grad()
def validation_loss(model, patches, abar, deterministic: bool, T: int) -> float:
    """Binary cross-entropy on fixed development patches with fixed times and noise."""
    image, mask, t, eps = patches
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
        if deterministic:
            logit = model.deterministic(image)
        else:
            logit = model(image, dfn.add_noise(2 * mask - 1, t, abar, eps), t.float() / T)
    return float(F.binary_cross_entropy_with_logits(logit.float(), mask))


def ema_update(ema, model, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)


def train(dataset: str, seed: int, cfg: TrainingConfig, run, deterministic: bool = False,
          device: str = "cuda") -> None:
    """Train one model on the training split of `dataset` and write logs and checkpoints into `run.dir`."""
    device = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    generator = torch.Generator().manual_seed(seed)
    T = dfn.T_DEFAULT
    use_amp = cfg.mixed_precision and device.type == "cuda"

    train_samples = [load_sample(r) for r in read_split(dataset, "train")]
    dev_samples = [load_sample(r) for r in read_split(dataset, "dev")]
    sampler = PatchSampler(train_samples, cfg.patch_size, device, generator)

    fixed = torch.Generator().manual_seed(cfg.validation_seed)
    vx, vy = PatchSampler(dev_samples, cfg.patch_size, device, fixed)(cfg.validation_patches)
    vt = torch.randint(1, T + 1, (cfg.validation_patches,), generator=fixed).to(device)
    veps = torch.randn(vy.shape, generator=fixed).to(device)
    validation = (vx, vy, vt, veps)

    model = UNet(cfg.base_width).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.0)
    abar = dfn.cosine_alpha_bar(T).to(device)
    run.update(parameters=parameter_count(model), train_images=len(train_samples), dev_images=len(dev_samples))

    (run.dir / "checkpoints").mkdir()
    log = open(run.dir / "train_log.csv", "w", encoding="utf-8")
    log.write("step,loss,learning_rate,grad_norm,seconds\n")
    val_log = open(run.dir / "validation.csv", "w", encoding="utf-8")
    val_log.write("step,weights,loss\n")
    t0 = time.perf_counter()
    running, count = torch.zeros((), device=device), 0
    for step in range(cfg.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)
        image, mask = sampler(cfg.batch_size)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = loss_fn(model, image, mask, abar, deterministic, T)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        ema_update(ema, model, cfg.ema_decay)
        running += loss.detach()
        count += 1

        if (step + 1) % cfg.log_every == 0:
            log.write(f"{step + 1},{float(running) / count:.6g},{learning_rate(step, cfg):.6g},"
                      f"{float(grad_norm):.6g},{time.perf_counter() - t0:.1f}\n")
            log.flush()
            running, count = torch.zeros((), device=device), 0
        if (step + 1) % cfg.validate_every == 0 or step + 1 == cfg.steps:
            for name, m in (("model", model), ("ema", ema)):
                m.eval()
                val_log.write(f"{step + 1},{name},{validation_loss(m, validation, abar, deterministic, T):.6g}\n")
                m.train()
            val_log.flush()
        if (step + 1) % cfg.checkpoint_every == 0 or step + 1 == cfg.steps:
            state = {"step": step + 1, "model": model.state_dict(), "ema": ema.state_dict(),
                     "optimizer": optimizer.state_dict(), "deterministic": deterministic,
                     "base_width": cfg.base_width, "dataset": dataset, "seed": seed}
            name = "final.pt" if step + 1 == cfg.steps else f"step_{step + 1:06d}.pt"
            torch.save(state, run.dir / "checkpoints" / name)
    log.close()
    val_log.close()


def load_ema(path, device) -> tuple[UNet, dict]:
    """EMA weights of a checkpoint as an inference model, and the checkpoint's description."""
    state = torch.load(path, map_location=device)
    model = UNet(state.get("base_width", 32)).to(device).eval()
    model.load_state_dict(state["ema"])
    return model, {k: state.get(k) for k in ("dataset", "seed", "deterministic", "step")}
