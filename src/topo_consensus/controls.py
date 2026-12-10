"""Reference-set controls.

Candidates and the baseline are built from the mean of the first half of the
samples of a model. The same candidates are then selected with three reference
sets of equal size: the samples that produced the candidates (`same`), the
remaining samples of the same model (`independent`) and the first samples of a
model trained with another seed (`other_seed`), cleaned with that model's own
sample operation.

`cross_model_choices` keeps the candidates of the main analysis, built from all
samples of a model, and selects them with all samples of another model as
references. It uses no annotation.
"""

from __future__ import annotations

import numpy as np

from .consensus import LOSSES, loss_matrices, stored_losses
from .metrics import betti_matching_errors, cldice, dice
from .postprocess import baseline_name, candidate_set, references
from .selection import select_min_risk
from .topology import betti_numbers

REFERENCE_SETS = ("same", "independent", "other_seed")


def image_controls(probs: np.ndarray, other_probs: np.ndarray, label, sample_operation: str,
                   aggregate_operation: str, other_sample_operation: str, half: int, tolerance: float) -> list[dict]:
    """Choices and metrics of the baseline, the candidate oracles and the consensus rules for one image."""
    if len(probs) < 2 * half or len(other_probs) < half:
        raise ValueError("not enough samples for the reference-set controls")
    refs = {"same": references(probs[:half], sample_operation),
            "independent": references(probs[half:2 * half], sample_operation),
            "other_seed": references(other_probs[:half], other_sample_operation)}
    named = candidate_set(probs[:half].mean(0), aggregate_operation)
    names, cands = [n for n, _ in named], [m for _, m in named]
    C = len(cands)
    preds, targets = [], []
    for r in REFERENCE_SETS:
        preds += [a for a in cands for _ in range(half)]
        targets += refs[r] * C
    preds += cands
    targets += [label] * C
    bm = betti_matching_errors(preds, targets)
    n = C * half
    metrics = {"bm": bm[3 * n:].sum(1), "bm0": bm[3 * n:, 0], "bm1": bm[3 * n:, 1],
               "dice": np.array([dice(a, label) for a in cands]), "cldice": np.array([cldice(a, label) for a in cands])}
    baseline = names.index(baseline_name(aggregate_operation))

    def row(refs_name, rule, j):
        return {"references": refs_name, "rule": rule, "selected": names[j],
                **{m: float(metrics[m][j]) for m in ("bm", "bm0", "bm1", "dice", "cldice")}}

    ok = np.flatnonzero((metrics["dice"] >= metrics["dice"][baseline] - tolerance)
                        & (metrics["cldice"] >= metrics["cldice"][baseline] - tolerance))
    rows = [row("none", "baseline", baseline), row("none", "candidate_oracle", int(np.argmin(metrics["bm"]))),
            row("none", "constrained_candidate_oracle", int(ok[np.argmin(metrics["bm"][ok])]))]
    for k, r in enumerate(REFERENCE_SETS):
        risk_bm = bm[k * n:(k + 1) * n].sum(1).astype(np.int16).reshape(C, half)
        rows.append(row(r, "mbr_bm", select_min_risk(risk_bm.mean(1), baseline)))
        losses = stored_losses(loss_matrices(cands, refs[r]))
        for loss in LOSSES:
            rows.append(row(r, f"mbr_{loss}", select_min_risk(losses[loss].mean(1), baseline)))
    return rows


def cross_model_choices(probs: np.ndarray, other_probs: np.ndarray, aggregate_operation: str,
                        other_sample_operation: str) -> dict:
    """Consensus choices for one image with the candidates of one model and the references of another.

    The candidates and the baseline are built from the mean of `probs`, as in the main analysis. The references
    are the samples in `other_probs`, cleaned with the sample operation of their model. Returns the candidate
    names and foreground fractions, the baseline index, the choices of MBR_BM and of the other consensus losses,
    the Betti matching errors (C, K, 2) between candidates and references and the Betti numbers (K, 2) of the
    references.
    """
    refs = references(other_probs, other_sample_operation)
    named = candidate_set(probs.mean(0), aggregate_operation)
    names, cands = [n for n, _ in named], [m for _, m in named]
    C, K = len(cands), len(refs)
    bm = betti_matching_errors([a for a in cands for _ in range(K)], refs * C).astype(np.int16).reshape(C, K, 2)
    baseline = names.index(baseline_name(aggregate_operation))
    losses = stored_losses(loss_matrices(cands, refs))
    choices = {"mbr_bm": select_min_risk(bm.sum(-1).mean(1), baseline)}
    for loss in LOSSES:
        choices[f"mbr_{loss}"] = select_min_risk(losses[loss].mean(1), baseline)
    return {"names": names, "cand_area": np.array([a.mean() for a in cands]), "baseline": baseline,
            "choices": choices, "cand_ref_bm": bm, "ref_betti": np.array([betti_numbers(r) for r in refs])}
