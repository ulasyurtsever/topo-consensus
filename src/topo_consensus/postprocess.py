"""Binarisation, cleaning operations and the candidate set derived from a mean map."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters

from .topology import FOREGROUND_STRUCTURE, as_bool

THRESHOLD = 0.5
OPERATIONS = ("remove10", "remove30", "remove100", "close1", "close2", "remove30_close1")
CANDIDATE_THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
HYSTERESIS = ((0.3, 0.5), (0.2, 0.5), (0.3, 0.6))


def apply_operation(mask, operation: str) -> np.ndarray:
    """Apply a cleaning operation to a binary mask.

    `removeA` deletes 8-connected components with fewer than A pixels and
    `closeR` is a morphological closing with a disk of radius R. Operations
    joined by an underscore are applied from left to right.
    """
    m = as_bool(mask)
    for step in operation.split("_"):
        if step.startswith("remove"):
            area = int(step[len("remove"):])
            labels, n = ndi.label(m, structure=FOREGROUND_STRUCTURE)
            if n:
                small = np.bincount(labels.ravel()) < area
                small[0] = False
                m = m & ~small[labels]
        elif step.startswith("close"):
            r = int(step[len("close"):])
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            disk = (yy ** 2 + xx ** 2) <= r * r
            m = ndi.binary_closing(m, structure=disk, border_value=0)
        else:
            raise ValueError(f"unknown operation: {operation}")
    return m


def references(probs: np.ndarray, sample_operation: str) -> list[np.ndarray]:
    """Cleaned binary samples z_k = c_s(p_k >= 0.5)."""
    return [apply_operation(p >= THRESHOLD, sample_operation) for p in probs]


def candidate_set(mean_prob: np.ndarray, aggregate_operation: str) -> list[tuple[str, np.ndarray]]:
    """Named candidate masks derived from the mean probability map, in a fixed order.

    Global thresholds are kept as they are, cleaned with the aggregate operation
    c_m, or cleaned by removing components smaller than 100 pixels; duplicate
    variants are dropped when c_m is that removal. Hysteresis thresholdings are
    followed by c_m. The baseline is `thr0.5_<c_m>`.
    """
    variants = list(dict.fromkeys(["none", aggregate_operation, "remove100"]))
    out = []
    for t in CANDIDATE_THRESHOLDS:
        binary = mean_prob >= t
        for v in variants:
            out.append((f"thr{t:.1f}_{v}", binary if v == "none" else apply_operation(binary, v)))
    for low, high in HYSTERESIS:
        binary = filters.apply_hysteresis_threshold(mean_prob, low, high)
        out.append((f"hyst{low:.1f}-{high:.1f}_{aggregate_operation}", apply_operation(binary, aggregate_operation)))
    return out


def baseline_name(aggregate_operation: str) -> str:
    return f"thr{THRESHOLD:.1f}_{aggregate_operation}"
