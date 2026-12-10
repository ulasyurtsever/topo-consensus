"""Overlap and topology metrics for binary masks.

The Betti matching error (Stucki et al., ICML 2023) is computed with the
Betti-Matching-3D library, which implements the vertex construction of a
sublevel-set filtration. Padding a mask with a one-pixel background frame and
passing it to the library unchanged yields the dual construction, in which the
foreground is 8-connected and the background 4-connected (Bleile et al., 2022).
Background components then correspond to foreground holes and background loops
to foreground components, and every foreground component is a finite bar.
"""

from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize

from .topology import as_bool, betti_numbers


def dice(pred, target) -> float:
    """Dice coefficient; 1 when both masks are empty."""
    p, g = as_bool(pred), as_bool(target)
    denominator = p.sum() + g.sum()
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / denominator)


def cldice(pred, target) -> float:
    """Centerline Dice (Shit et al., CVPR 2021).

    Returns 1 when both masks are empty and 0 when exactly one of them is.
    """
    p, g = as_bool(pred), as_bool(target)
    if not p.any() and not g.any():
        return 1.0
    if not p.any() or not g.any():
        return 0.0
    sp, sg = skeletonize(p), skeletonize(g)
    tprec = np.logical_and(sp, g).sum() / max(sp.sum(), 1)
    tsens = np.logical_and(sg, p).sum() / max(sg.sum(), 1)
    if tprec + tsens == 0:
        return 0.0
    return float(2.0 * tprec * tsens / (tprec + tsens))


def betti_number_errors(pred, target) -> tuple[int, int]:
    """Absolute differences of the Betti numbers of two masks."""
    p0, p1 = betti_numbers(pred)
    g0, g1 = betti_numbers(target)
    return abs(p0 - g0), abs(p1 - g1)


def _library_input(mask) -> np.ndarray:
    return np.ascontiguousarray(np.pad(as_bool(mask), 1).astype(np.float64))


def betti_matching_errors(preds, targets, chunk: int = 16) -> np.ndarray:
    """Betti matching errors of paired masks.

    Returns an integer array of shape (n, 2) with the number of unmatched bars
    of dimension 0 (components) and 1 (holes), summed over both masks of each
    pair. Pairs are passed to the library in chunks to bound memory use, and the
    library computes the pairs of a chunk independently in parallel threads.
    """
    import betti_matching

    preds, targets = list(preds), list(targets)
    if len(preds) != len(targets):
        raise ValueError("preds and targets differ in length")
    results = []
    for i in range(0, len(preds), chunk):
        results.extend(betti_matching.compute_matching(
            [_library_input(p) for p in preds[i:i + chunk]],
            [_library_input(t) for t in targets[i:i + chunk]]))
    errors = np.zeros((len(results), 2), dtype=np.int64)
    for n, r in enumerate(results):
        u1 = list(r.num_unmatched_input1) + [0, 0]
        u2 = list(r.num_unmatched_input2) + [0, 0]
        # Library dimension 1 holds foreground components, dimension 0 holes.
        errors[n] = (u1[1] + u2[1], u1[0] + u2[0])
    return errors


def feature_coverage(preds, target, chunk: int = 16) -> dict:
    """Which annotated components and holes each prediction matches.

    A feature of the annotation is identified by its dimension and the birth
    and death coordinates of its bar, which depend on the annotation only.
    Returns the sorted feature keys and a boolean array of shape
    (number of predictions, number of features).
    """
    import betti_matching

    g = _library_input(target)
    ps = [_library_input(p) for p in preds]
    results = []
    for i in range(0, len(ps), chunk):
        part = ps[i:i + chunk]
        results.extend(betti_matching.compute_matching(part, [g] * len(part)))

    def keys(birth, death, dim):
        b = np.asarray(birth, dtype=np.int64).reshape(-1, 2)
        d = np.asarray(death, dtype=np.int64).reshape(-1, 2)
        return [(dim, *map(int, x), *map(int, y)) for x, y in zip(b, d)]

    features, matched = None, []
    for r in results:
        hit, all_keys = set(), []
        for library_dim, dim in ((1, 0), (0, 1)):
            m = keys(r.input2_matched_birth_coordinates[library_dim],
                     r.input2_matched_death_coordinates[library_dim], dim)
            u = keys(r.input2_unmatched_birth_coordinates[library_dim],
                     r.input2_unmatched_death_coordinates[library_dim], dim)
            hit.update(m)
            all_keys += m + u
        all_keys = sorted(all_keys)
        if features is None:
            features = all_keys
        elif all_keys != features:
            raise RuntimeError("annotation features differ between predictions")
        matched.append([k in hit for k in features])
    features = features or []
    return {"features": features,
            "matched": np.array(matched, dtype=bool).reshape(len(ps), len(features))}
