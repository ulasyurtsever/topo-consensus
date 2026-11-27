"""Label-free quantities computed from the predictions of one image.

Nothing in this module uses the annotation. Metrics against the annotation
and the oracles are computed in `evaluation`.
"""

from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize

from .fusion import staple
from .metrics import betti_matching_errors
from .postprocess import THRESHOLD, apply_operation, baseline_name, candidate_set, references
from .topology import betti_numbers, crossing_count, persistence_diagram

FUSION_RULES = ("mean_raw", "majority", "majority_clean", "staple", "staple_clean")
LOSSES = ("count", "euler", "hamming", "dice", "cldice")
SAMPLE_LOSSES = ("dice", "cldice")


def fusion_masks(probs: np.ndarray, aggregate_operation: str) -> list[np.ndarray]:
    """Thresholded mean, majority vote and STAPLE, without and with the aggregate operation."""
    binary = [p >= THRESHOLD for p in probs]
    majority = np.mean(binary, axis=0) >= 0.5
    fused = staple(binary) >= 0.5
    return [probs.mean(0) >= THRESHOLD, majority, apply_operation(majority, aggregate_operation),
            fused, apply_operation(fused, aggregate_operation)]


def loss_matrices(candidates, refs) -> dict[str, np.ndarray]:
    """Losses of shape (C, K) between candidates and references.

    count: L1 distance between Betti-number vectors; euler: indicator of
    different Euler characteristics; hamming: number of differing pixels;
    dice and cldice: one minus the respective overlap.

    The Hamming loss is the integer count of differing pixels, so that equal
    risks compare equal in the tie rule of `selection.select_min_risk`. All
    masks of an image have the same size, so the choice is that of the
    fraction. Dice and clDice are computed in float64 from exact pixel counts.
    """
    if candidates[0].size >= 2 ** 24:
        raise ValueError("pixel counts are exact in float32 only below 2**24 pixels")
    A = np.stack([a.ravel() for a in candidates]).astype(np.float32)
    R = np.stack([r.ravel() for r in refs]).astype(np.float32)
    ba = np.array([betti_numbers(a) for a in candidates])
    br = np.array([betti_numbers(r) for r in refs])
    count = np.abs(ba[:, None, 0] - br[None, :, 0]) + np.abs(ba[:, None, 1] - br[None, :, 1])
    euler = ((ba[:, 0] - ba[:, 1])[:, None] != (br[:, 0] - br[:, 1])[None, :]).astype(float)

    def counts(x: np.ndarray) -> np.ndarray:
        # Products and sums of 0/1 masks in float32 are exact integers below 2**24 pixels. They become int64
        # before any sum that could leave that range.
        return np.rint(x).astype(np.int64)

    inter = counts(A @ R.T)
    sa, sr = counts(A.sum(1))[:, None], counts(R.sum(1))[None, :]
    hamming = sa + sr - 2 * inter
    total = sa + sr
    dice = 1 - np.where(total > 0, 2 * inter / np.maximum(total, 1), 1.0)
    SA = np.stack([skeletonize(a).ravel() for a in candidates]).astype(np.float32)
    SR = np.stack([skeletonize(r).ravel() for r in refs]).astype(np.float32)
    tprec = counts(SA @ R.T) / np.maximum(counts(SA.sum(1))[:, None], 1)
    tsens = counts(A @ SR.T) / np.maximum(counts(SR.sum(1))[None, :], 1)
    cl = np.where(tprec + tsens > 0, 2 * tprec * tsens / np.maximum(tprec + tsens, 1e-12), 0.0)
    empty_a, empty_r = (sa == 0), (sr == 0)
    cl = np.where(empty_a & empty_r, 1.0, np.where(empty_a | empty_r, 0.0, cl))
    return {"count": count, "euler": euler, "hamming": hamming, "dice": dice, "cldice": 1 - cl}


def stored_losses(losses: dict) -> dict[str, np.ndarray]:
    """Losses in their stored precision: pixel counts as int32, the other losses as float64.

    Choices made in memory then agree with choices made from stored arrays.
    """
    return {k: v.astype(np.int32 if k == "hamming" else np.float64) for k, v in losses.items()}


def pairwise_bm(masks) -> np.ndarray:
    """Symmetric (K, K, 2) Betti matching errors between all pairs of masks."""
    K = len(masks)
    ii, jj = np.triu_indices(K, 1)
    upper = betti_matching_errors([masks[i] for i in ii], [masks[j] for j in jj]).astype(np.int16)
    out = np.zeros((K, K, 2), np.int16)
    out[ii, jj] = upper
    return out + out.transpose(1, 0, 2)


def image_consensus(probs: np.ndarray, sample_operation: str, aggregate_operation: str,
                    tau: float = 0.5, kappa: float = 0.5) -> tuple[dict, dict]:
    """Label-free arrays of one image and the masks needed for its evaluation.

    probs: (K, H, W) probabilities. Returns (arrays, masks): arrays holds the
    candidate names, the baseline index, the Betti matching errors between
    candidates and references (C, K, 2) and between references (K, K, 2), the
    other losses, the crossing counts of the raw samples (K, 2) and the Betti
    numbers and areas used to describe cleaning; masks holds the candidates,
    the references and the fusion masks.
    """
    refs = references(probs, sample_operation)
    named = candidate_set(probs.mean(0), aggregate_operation)
    names, cands = [n for n, _ in named], [m for _, m in named]
    C, K = len(cands), len(refs)
    cand_ref = betti_matching_errors([a for a in cands for _ in range(K)], refs * C).astype(np.int16)
    losses = loss_matrices(cands, refs)
    ref_losses = loss_matrices(refs, refs)
    crossing = []
    for p in probs:
        diagram = persistence_diagram(p)
        crossing.append([crossing_count(diagram, tau, kappa, 0), crossing_count(diagram, tau, kappa, 1)])
    raw = probs.mean(0) >= THRESHOLD
    arrays = {
        "names": np.array(names), "baseline": np.array(names.index(baseline_name(aggregate_operation))),
        "cand_ref_bm": cand_ref.reshape(C, K, 2), "ref_ref_bm": pairwise_bm(refs),
        **{f"cand_ref_{k}": v for k, v in stored_losses({k: losses[k] for k in LOSSES}).items()},
        **{f"ref_ref_{k}": v for k, v in stored_losses({k: ref_losses[k] for k in SAMPLE_LOSSES}).items()},
        "crossing": np.array(crossing),
        "cand_betti": np.array([betti_numbers(a) for a in cands]),
        "cand_area": np.array([a.mean() for a in cands]),
        "raw_mean_betti": np.array(betti_numbers(raw)), "raw_mean_area": np.array(float(raw.mean())),
    }
    return arrays, {"candidates": cands, "references": refs, "fusion": fusion_masks(probs, aggregate_operation)}
