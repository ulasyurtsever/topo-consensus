"""Metrics against the annotation, oracles and coverage of annotated features."""

from __future__ import annotations

import numpy as np

from .metrics import betti_matching_errors, cldice, dice
from .topology import betti_numbers

METRICS = ("bm", "bm0", "bm1", "dice", "cldice", "beta0_error", "beta1_error")
GROUPS = {"candidate": "cand", "sample": "ref", "fusion": "fusion"}


def mask_metrics(masks, label) -> dict[str, np.ndarray]:
    bm = betti_matching_errors(masks, [label] * len(masks)).astype(np.int16)
    return {"bm0": bm[:, 0], "bm1": bm[:, 1], "bm": bm.sum(1).astype(np.int16),
            "dice": np.array([dice(m, label) for m in masks]),
            "cldice": np.array([cldice(m, label) for m in masks]),
            "betti": np.array([betti_numbers(m) for m in masks])}


def image_evaluation(masks: dict, label) -> dict[str, np.ndarray]:
    """Metrics of the candidates, references and fusion masks of one image."""
    out = {"label_betti": np.array(betti_numbers(label))}
    for prefix, group in (("cand", masks["candidates"]), ("ref", masks["references"]), ("fusion", masks["fusion"])):
        for name, values in mask_metrics(group, label).items():
            out[f"{prefix}_{name}"] = values
    return out


def metrics_of(evaluation: dict, kind: str, index: int) -> dict[str, float]:
    p = GROUPS[kind]
    beta = evaluation[f"{p}_betti"][index]
    label = evaluation["label_betti"]
    return {"bm": float(evaluation[f"{p}_bm"][index]), "bm0": float(evaluation[f"{p}_bm0"][index]),
            "bm1": float(evaluation[f"{p}_bm1"][index]), "dice": float(evaluation[f"{p}_dice"][index]),
            "cldice": float(evaluation[f"{p}_cldice"][index]),
            "beta0_error": float(abs(beta[0] - label[0])), "beta1_error": float(abs(beta[1] - label[1]))}


def mean_metrics(evaluation: dict, choices: list[tuple[str, int]]) -> dict[str, float]:
    rows = [metrics_of(evaluation, kind, i) for kind, i in choices]
    return {m: float(np.mean([r[m] for r in rows])) for m in METRICS}


def oracles(evaluation: dict, baseline: int, tolerance: float) -> dict[str, tuple[str, int]]:
    """Oracle choices. The constrained oracles keep, for the image at hand, Dice and
    clDice at most `tolerance` below those of the baseline; if no sample meets
    this condition, the constrained sample oracle returns the baseline."""
    cb, rb = evaluation["cand_bm"], evaluation["ref_bm"]
    bd, bc = evaluation["cand_dice"][baseline], evaluation["cand_cldice"][baseline]
    out = {"candidate_oracle": ("candidate", int(np.argmin(cb))), "sample_oracle": ("sample", int(np.argmin(rb)))}
    ok = np.flatnonzero((evaluation["cand_dice"] >= bd - tolerance) & (evaluation["cand_cldice"] >= bc - tolerance))
    out["constrained_candidate_oracle"] = ("candidate", int(ok[np.argmin(cb[ok])]))
    ok = np.flatnonzero((evaluation["ref_dice"] >= bd - tolerance) & (evaluation["ref_cldice"] >= bc - tolerance))
    out["constrained_sample_oracle"] = ("sample", int(ok[np.argmin(rb[ok])])) if len(ok) else ("candidate", baseline)
    return out


def available_and_realized(evaluation: dict, baseline: int, chosen: int) -> dict[str, float]:
    """Available improvement G (candidate oracle) and realized gain D of a candidate choice."""
    cb = evaluation["cand_bm"]
    return {"available_gain": float(cb[baseline] - cb.min()), "realized_gain": float(cb[baseline] - cb[chosen])}


def coverage_summary(matched: np.ndarray, dims: np.ndarray) -> dict:
    """Coverage of annotated features by the references.

    matched: (K, F) boolean; dims: (F,) with 0 for components and 1 for holes.
    The coverage of a feature is the fraction of references that match it; a
    feature is missed by the majority when its coverage is below one half.
    """
    c = matched.mean(0) if matched.shape[0] else np.zeros(matched.shape[1])
    out = {}
    for suffix, sel in (("", np.ones(len(dims), bool)), ("_components", dims == 0), ("_holes", dims == 1)):
        n = int(sel.sum())
        out[f"n_features{suffix}"] = n
        out[f"coverage{suffix}"] = float(c[sel].mean()) if n else np.nan
        out[f"majority_missed{suffix}"] = int((c[sel] < 0.5).sum())
        out[f"majority_missed_fraction{suffix}"] = float((c[sel] < 0.5).mean()) if n else np.nan
        out[f"never_matched{suffix}"] = int((c[sel] == 0).sum())
    return out
