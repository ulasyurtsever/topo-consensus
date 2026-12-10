"""Topological descriptors of binary masks and probability maps.

Binary masks use 8-connectivity for the foreground and 4-connectivity for the
background. Probability maps are filtered by superlevel sets on a cubical
complex whose top-dimensional cells are the pixels, which gives the same
connectivity convention at every threshold.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FOREGROUND_STRUCTURE = ndi.generate_binary_structure(2, 2)
BACKGROUND_STRUCTURE = ndi.generate_binary_structure(2, 1)


def as_bool(mask) -> np.ndarray:
    """Boolean array whose nonzero entries are foreground.

    Boolean arrays decoded from 1-bit PNG files may store true values as the
    byte 255, which some image routines misread; the view normalises them.
    """
    a = np.asarray(mask)
    if a.dtype == bool:
        return a.view(np.uint8) != 0
    return a != 0


def betti_numbers(mask) -> tuple[int, int]:
    """Number of foreground components and of holes of a binary mask."""
    m = as_bool(mask)
    b0 = int(ndi.label(m, structure=FOREGROUND_STRUCTURE)[1])
    background = np.pad(~m, 1, constant_values=True)
    b1 = int(ndi.label(background, structure=BACKGROUND_STRUCTURE)[1]) - 1
    return b0, b1


def persistence_diagram(prob: np.ndarray) -> np.ndarray:
    """Persistence diagram of the superlevel-set filtration of a probability map.

    Returns an array with rows (dimension, upper, lower): a bar is alive for
    thresholds t with lower < t <= upper. The essential component has
    lower = -inf.
    """
    import gudhi

    f = np.asarray(prob, dtype=np.float64)
    pairs = gudhi.CubicalComplex(top_dimensional_cells=-f).persistence()
    rows = [(dim, -birth, -death) for dim, (birth, death) in pairs]
    if not rows:
        return np.zeros((0, 3), dtype=np.float64)
    return np.array(rows, dtype=np.float64)


def crossing_count(diagram: np.ndarray, tau: float = 0.5, kappa: float = 0.5, dim: int = 0) -> float:
    """Soft count of the finite bars of dimension `dim` that cross the threshold `tau`.

    A bar (upper, lower) with upper >= tau > lower contributes
    min(min(upper - tau, tau - lower) / kappa, 1). On a binary map with
    tau = kappa = 0.5 the count equals max(beta_0 - 1, 0) for dim = 0 and
    beta_1 for dim = 1.
    """
    if len(diagram) == 0:
        return 0.0
    d = diagram[diagram[:, 0] == dim]
    d = d[np.isfinite(d[:, 2])]
    crossing = (d[:, 1] >= tau) & (d[:, 2] < tau)
    margin = np.minimum(d[crossing, 1] - tau, tau - d[crossing, 2])
    return float(np.minimum(margin / kappa, 1.0).sum())
