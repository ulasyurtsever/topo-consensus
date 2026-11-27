"""Prediction pools: diffusion samples and ensemble predictions for every image of a split.

Each pool stores one file per image, `<image_id>.npz`, with the array `probs`
of shape (K, H, W) in float16. Diffusion samples of an image are drawn with a
generator seeded from the sampling seed and the image identifier, so a pool can
be regenerated image by image.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from . import diffusion as dfn
from .data import crop, image_tensor, load_image, pad, read_split


def image_seed(seed: int, image_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()[:12], 16)


def _synchronize(device: torch.device) -> None:
    """Wait for queued GPU work so that the measured times cover the computation."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def diffusion_pool(model, dataset: str, split: str, sampling_seed: int, num_samples: int, num_steps: int,
                   chunk: int, out_dir, device) -> list[dict]:
    """Draw `num_samples` samples per image and write them to `out_dir`. Returns per-image timings."""
    device = torch.device(device)
    abar = dfn.cosine_alpha_bar().to(device)
    timings = []
    for row in read_split(dataset, split):
        image_id = row["image_id"]
        x, size = pad(image_tensor(load_image(row)).to(device))
        generator = torch.Generator(device=device).manual_seed(image_seed(sampling_seed, image_id))
        _synchronize(device)
        t0 = time.perf_counter()
        parts = []
        for start in range(0, num_samples, chunk):
            n = min(chunk, num_samples - start)
            parts.append(crop(dfn.sample(model, x, n, num_steps, abar, generator), size).float().cpu())
        _synchronize(device)
        seconds = time.perf_counter() - t0
        probs = torch.cat(parts).numpy()
        np.savez_compressed(out_dir / f"{image_id}.npz", probs=probs.astype(np.float16))
        timings.append({"image_id": image_id, "height": size[0], "width": size[1], "samples": num_samples,
                        "steps": num_steps, "seconds": seconds})
    return timings


@torch.no_grad()
def ensemble_pool(members, dataset: str, split: str, out_dir, device) -> list[dict]:
    """Probabilities of every ensemble member for every image, in member order.

    On a GPU the members run in bfloat16 autocast; on a CPU they run in float32.
    """
    device = torch.device(device)
    timings = []
    for row in read_split(dataset, split):
        image_id = row["image_id"]
        x, size = pad(image_tensor(load_image(row)).to(device))
        _synchronize(device)
        t0 = time.perf_counter()
        probs = []
        for m in members:
            zero = torch.zeros((1, 1, *x.shape[-2:]), device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logit = m(x[None], zero, torch.zeros(1, device=device))
            probs.append(crop(torch.sigmoid(logit.float())[0, 0], size).cpu().numpy())
        _synchronize(device)
        seconds = time.perf_counter() - t0
        np.savez_compressed(out_dir / f"{image_id}.npz", probs=np.stack(probs).astype(np.float16))
        timings.append({"image_id": image_id, "height": size[0], "width": size[1], "samples": len(members),
                        "seconds": seconds})
    return timings


def model_key(dataset: str, generator: str, seed: int) -> str:
    """Identifier of a trained model: one per diffusion training seed and one per ensemble."""
    return f"{dataset}_ensemble" if generator == "ensemble" else f"{dataset}_diffusion_seed{seed}"


def pool_info(meta: dict) -> dict:
    """Dataset, split, generator, training seed and model key of a pool from its run metadata."""
    s = meta["settings"]
    return {"dataset": s["dataset"], "split": s["split"], "generator": s["generator"], "seed": s["seed"],
            "model": model_key(s["dataset"], s["generator"], s["seed"])}


def load_pool(pool_dir, image_id: str, num_samples: int | None = None) -> np.ndarray:
    """Probabilities of one image as float64, optionally restricted to the first samples."""
    probs = np.load(pool_dir / f"{image_id}.npz")["probs"].astype(np.float64)
    return probs[:num_samples] if num_samples else probs
