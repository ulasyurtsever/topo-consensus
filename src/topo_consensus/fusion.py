"""Binary STAPLE (Warfield, Zou and Wells, IEEE TMI 2004).

Each rater j has a sensitivity p_j and a specificity q_j, estimated by
expectation-maximisation together with the per-pixel foreground probability W.
The foreground prior f is a constant: the mean foreground fraction of the
raters over the whole image. Sensitivities and specificities start at 0.99,
and the iteration stops when W changes by less than the tolerance at every
pixel or after the maximum number of iterations.
"""

from __future__ import annotations

import numpy as np


def staple(masks, max_iter: int = 100, tol: float = 1e-6, init: float = 0.99) -> np.ndarray:
    """Foreground probability of shape (H, W) from binary masks of shape (N, H, W)."""
    shape = np.asarray(masks).shape[1:]
    D = np.asarray(masks).reshape(len(masks), -1).astype(np.float64)
    f = float(D.mean())
    if f <= 0.0:
        return np.zeros(shape)
    if f >= 1.0:
        return np.ones(shape)
    p = np.full(D.shape[0], init)
    q = np.full(D.shape[0], init)
    W = D.mean(0)
    eps = 1e-12
    for _ in range(max_iter):
        lp, l1p = np.log(np.clip(p, eps, 1)), np.log(np.clip(1 - p, eps, 1))
        lq, l1q = np.log(np.clip(q, eps, 1)), np.log(np.clip(1 - q, eps, 1))
        a = np.log(f) + lp @ D + l1p @ (1 - D)
        b = np.log(1 - f) + lq @ (1 - D) + l1q @ D
        m = np.maximum(a, b)
        W_new = np.exp(a - m) / (np.exp(a - m) + np.exp(b - m))
        sw, s1w = W_new.sum(), (1 - W_new).sum()
        p = (D @ W_new) / max(sw, eps)
        q = ((1 - D) @ (1 - W_new)) / max(s1w, eps)
        change = float(np.abs(W_new - W).max())
        W = W_new
        if change < tol:
            break
    return W.reshape(shape)
