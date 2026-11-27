"""Settings chosen on development data and carried over to the test evaluation.

These are the cleaning operations c_s and c_m of every model, the fixed
candidate of every dataset and generator, and the energy weights of every
model and number of samples. They are stored in one JSON file that the test
evaluation reads without refitting anything.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import optimize

from .metrics import betti_matching_errors
from .postprocess import THRESHOLD, apply_operation

ROLES = ("c_m", "remove100", "uncleaned")


def cleaning_errors(probs: np.ndarray, label, operations) -> tuple[np.ndarray, np.ndarray]:
    """Betti matching errors of each operation applied to the thresholded mean (ops,)
    and to each thresholded sample (ops, K)."""
    mean = probs.mean(0) >= THRESHOLD
    binary = [p >= THRESHOLD for p in probs]
    masks = []
    for op in operations:
        masks.append(apply_operation(mean, op))
        masks += [apply_operation(b, op) for b in binary]
    bm = betti_matching_errors(masks, [label] * len(masks)).sum(1).reshape(len(operations), 1 + len(binary))
    return bm[:, 0], bm[:, 1:]


def choose_cleaning(mean_errors: np.ndarray, sample_errors: np.ndarray, operations) -> tuple[str, str]:
    """Operations with the lowest mean error on the development images.

    mean_errors: (images, ops); sample_errors: (images, ops, K). Ties are
    resolved by the alphabetical order of the operation names.
    """
    order = sorted(range(len(operations)), key=lambda i: operations[i])
    m = mean_errors.mean(0)[order]
    s = sample_errors.transpose(1, 0, 2).reshape(len(operations), -1).mean(1)[order]
    return operations[order[int(np.argmin(s))]], operations[order[int(np.argmin(m))]]


def candidate_roles(name: str, aggregate_operation: str) -> list[tuple]:
    """Role-based identities (low, high, hysteresis, role) of a candidate.

    The role is `c_m` for the model's aggregate operation, `remove100` for the
    removal of components below 100 pixels and `uncleaned` for no operation. A
    candidate can hold two roles when c_m is itself the 100-pixel removal, so
    the same identity exists for every model of a group.
    """
    m = re.match(r"(thr|hyst)([0-9.]+)(?:-([0-9.]+))?_(.+)$", name)
    kind, low, high, op = m.group(1), float(m.group(2)), m.group(3), m.group(4)
    high = low if kind == "thr" else float(high)
    if kind == "hyst":
        roles = ["c_m"]
    elif op == "none":
        roles = ["uncleaned"]
    else:
        roles = (["c_m"] if op == aggregate_operation else []) + (["remove100"] if op == "remove100" else [])
    return [(low, high, int(kind == "hyst"), r) for r in roles]


def choose_fixed_candidate(models: list[dict], tolerance: float) -> tuple | None:
    """Candidate identity with the largest mean BM gain over the baseline on development data.

    Each model contributes `names`, `aggregate_operation`, `baseline` and the
    per-image arrays `cand_bm`, `cand_dice` and `cand_cldice` of shape
    (images, C). Only identities present for every model are eligible, gains and
    overlap differences are averaged over images and then over models, and
    identities whose mean Dice or clDice falls more than `tolerance` below the
    baseline are excluded.
    """
    table = {}
    for k, m in enumerate(models):
        b = int(m["baseline"])
        for c, name in enumerate(m["names"]):
            for identity in candidate_roles(str(name), m["aggregate_operation"]):
                table.setdefault(identity, {})[k] = (
                    float((m["cand_bm"][:, b] - m["cand_bm"][:, c]).mean()),
                    float((m["cand_dice"][:, c] - m["cand_dice"][:, b]).mean()),
                    float((m["cand_cldice"][:, c] - m["cand_cldice"][:, b]).mean()))
    best, best_gain = None, -np.inf
    for identity in sorted(table):
        if len(table[identity]) != len(models):
            continue
        gain, d_dice, d_cldice = np.mean(list(table[identity].values()), axis=0)
        if d_dice >= -tolerance and d_cldice >= -tolerance and gain > best_gain:
            best, best_gain = identity, gain
    return best


def fixed_candidate_index(names, aggregate_operation: str, identity) -> int | None:
    """Index of the fixed candidate in a candidate set, or None if the fitted choice is the baseline."""
    if identity is None:
        return None
    hits = [c for c, n in enumerate(names) if tuple(identity) in candidate_roles(str(n), aggregate_operation)]
    if not hits:
        raise ValueError(f"the fixed candidate {tuple(identity)} is absent from this candidate set")
    return hits[0]


def fit_energy_weights(crossing: np.ndarray, label_betti: np.ndarray, penalty: float = 1e-6) -> np.ndarray:
    """Energy weights by moment matching.

    crossing: (images, K, 2) crossing counts of the samples; label_betti:
    (images, 2) Betti numbers of the annotations. The target moments are the
    means of max(beta_0 - 1, 0) and beta_1. The weights minimise the convex
    objective mean_i log mean_k exp(-lambda . T_ik) + lambda . target +
    penalty |lambda|^2 on statistics scaled to unit standard deviation.
    """
    target = np.array([(label_betti[:, 0] - (label_betti[:, 0] > 0)).mean(), label_betti[:, 1].mean()])
    scale = crossing.reshape(-1, crossing.shape[-1]).std(0) + 1e-12
    Z = crossing / scale
    mu = target / scale

    def objective(lam):
        a = -(Z @ lam)
        amax = a.max(1, keepdims=True)
        return (amax[:, 0] + np.log(np.exp(a - amax).mean(1))).mean() + lam @ mu + penalty * (lam @ lam)

    def gradient(lam):
        a = -(Z @ lam)
        w = np.exp(a - a.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        return -(w[..., None] * Z).sum(1).mean(0) + mu + 2 * penalty * lam

    result = optimize.minimize(objective, np.zeros(Z.shape[-1]), jac=gradient, method="L-BFGS-B")
    return result.x / scale


def read_settings(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_settings(path: str | Path, settings: dict) -> None:
    Path(path).write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")
