"""Split files, images, annotations and training patches.

Images are RGB and scaled to [-1, 1]. Annotations are binarised with the rule
value > 127. The network halves the resolution three times, so inputs are
padded by reflection to a multiple of 8 and outputs are cropped back.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .runs import data_root, splits_dir

DATASETS = ("crack500", "deepcrack", "topomortar")
DATASET_DIRS = {"crack500": "CRACK500", "deepcrack": "DeepCrack", "topomortar": "TopoMortar"}
MULTIPLE = 8


@dataclass
class Sample:
    dataset: str
    image_id: str
    split: str
    source: str
    image: np.ndarray            # (H, W, 3) uint8
    label: np.ndarray            # (H, W) bool


def read_split(dataset: str, split: str | None = None) -> list[dict]:
    with open(splits_dir() / f"{dataset}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r["split"] == split]


def read_binary(path: Path) -> np.ndarray:
    a = np.array(Image.open(path))
    return a.view(np.uint8) != 0 if a.dtype == bool else a > 127


def load_image(row: dict) -> np.ndarray:
    """RGB image of a split row as (H, W, 3) uint8."""
    return np.array(Image.open(data_root() / DATASET_DIRS[row["dataset"]] / row["image"]).convert("RGB"))


def load_sample(row: dict) -> Sample:
    """Image and annotation of a split row."""
    label = read_binary(data_root() / DATASET_DIRS[row["dataset"]] / row["label"])
    return Sample(row["dataset"], row["image_id"], row["split"], row["source"], load_image(row), label)


def image_tensor(image: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 to (3, H, W) float32 in [-1, 1]."""
    return torch.from_numpy(image).permute(2, 0, 1).float().div(127.5).sub(1.0)


def pad(x: torch.Tensor, multiple: int = MULTIPLE) -> tuple[torch.Tensor, tuple[int, int]]:
    """Reflection-pad the last two dimensions to a multiple of `multiple`; return the original size."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % multiple, (-W) % multiple
    if ph or pw:
        shape = x.shape
        x4 = x.reshape(-1, *shape[-3:]) if x.dim() >= 3 else x[None, None]
        x4 = torch.nn.functional.pad(x4, (0, pw, 0, ph), mode="reflect")
        x = x4.reshape(*shape[:-2], H + ph, W + pw)
    return x, (H, W)


def crop(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return x[..., :size[0], :size[1]]


class PatchSampler:
    """Random training patches with flips and rotations by multiples of 90 degrees.

    All images are kept on the device. Randomness comes from `generator` only.
    """

    def __init__(self, samples: list[Sample], patch: int, device: torch.device, generator: torch.Generator):
        self.patch = patch
        self.generator = generator
        self.images, self.labels = [], []
        for s in samples:
            g = torch.from_numpy(s.image).permute(2, 0, 1).contiguous()
            if min(g.shape[-2:]) < patch:
                raise ValueError(f"{s.image_id}: image smaller than the patch size")
            self.images.append(g.to(device))
            self.labels.append(torch.from_numpy(s.label.astype(np.uint8))[None].to(device))

    def __call__(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = self.generator
        chosen = torch.randint(0, len(self.images), (batch,), generator=rng).tolist()
        imgs, labs = [], []
        for i in chosen:
            g, e = self.images[i], self.labels[i]
            H, W = g.shape[-2:]
            r = int(torch.randint(0, H - self.patch + 1, (1,), generator=rng))
            c = int(torch.randint(0, W - self.patch + 1, (1,), generator=rng))
            imgs.append(g[:, r:r + self.patch, c:c + self.patch])
            labs.append(e[:, r:r + self.patch, c:c + self.patch])
        x = torch.stack(imgs).float().div(127.5).sub(1.0)
        y = torch.stack(labs).float()
        if torch.rand(1, generator=rng) < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        if torch.rand(1, generator=rng) < 0.5:
            x, y = x.flip(-2), y.flip(-2)
        k = int(torch.randint(0, 4, (1,), generator=rng))
        if k:
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
        return x.contiguous(), y.contiguous()
