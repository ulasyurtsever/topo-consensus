"""Label-free decision rules.

Every rule returns a pair (kind, index): `candidate` indexes the candidate set,
`sample` the cleaned samples and `fusion` the masks of
`consensus.FUSION_RULES`.
"""

from __future__ import annotations

import numpy as np

from .consensus import FUSION_RULES, LOSSES, SAMPLE_LOSSES


def minimisers(risk: np.ndarray) -> np.ndarray:
    """Indices whose risk lies within 1e-12 of the smallest one.

    Losses that count pixels or features are integers and compare exactly. For
    the float64 Dice and clDice risks, the tolerance absorbs rounding.
    """
    return np.flatnonzero(np.isclose(risk, risk.min(), rtol=0, atol=1e-12))


def select_min_risk(risk: np.ndarray, baseline: int) -> int:
    """Index of the smallest risk.

    Ties are resolved in favour of the baseline when it is among the minimisers
    and otherwise by the fixed candidate order.
    """
    m = minimisers(risk)
    return baseline if baseline in m else int(m[0])


def select_first_min(risk: np.ndarray) -> int:
    """Index of the smallest risk; ties are resolved by order (sample-level rules)."""
    return int(minimisers(risk)[0])


def candidate_bm(arrays: dict) -> np.ndarray:
    """Total Betti matching errors (C, K) between candidates and references."""
    return arrays["cand_ref_bm"].sum(-1)


def choose(arrays: dict, fixed_index: int | None, energy_weights) -> dict[str, tuple[str, int]]:
    """Choices of all label-free rules for one image."""
    baseline = int(arrays["baseline"])
    bm = candidate_bm(arrays)
    K = bm.shape[1]
    out = {"baseline": ("candidate", baseline)}
    for i, rule in enumerate(FUSION_RULES):
        out[rule] = ("fusion", i)
    out["fixed_candidate"] = ("candidate", baseline if fixed_index is None else fixed_index)
    out["mbr_bm"] = ("candidate", select_min_risk(bm.mean(1), baseline))
    for loss in LOSSES:
        out[f"mbr_{loss}"] = ("candidate", select_min_risk(arrays[f"cand_ref_{loss}"].mean(1), baseline))
    out["sample_mbr_bm"] = ("sample", select_first_min(arrays["ref_ref_bm"].sum(-1).sum(1) / max(K - 1, 1)))
    for loss in SAMPLE_LOSSES:
        out[f"sample_mbr_{loss}"] = ("sample", select_first_min(arrays[f"ref_ref_{loss}"].sum(1) / max(K - 1, 1)))
    crossing = arrays["crossing"]
    energy = energy_weights[0] * crossing[:, 0] + energy_weights[1] * crossing[:, 1]
    out["energy_clean"] = ("sample", int(np.argmin(energy)))
    return out


def reference_subset_choices(arrays: dict, group_size: int) -> list[int]:
    """MBR_BM choices with the references split into disjoint consecutive groups of `group_size`."""
    baseline = int(arrays["baseline"])
    bm = candidate_bm(arrays)
    return [select_min_risk(bm[:, j:j + group_size].mean(1), baseline) for j in range(0, bm.shape[1], group_size)]


def label_free_variables(arrays: dict, chosen: int, subsets: int = 4) -> dict:
    """Disagreement, decision margin, selection stability and effect of cleaning for one image."""
    baseline = int(arrays["baseline"])
    bm = candidate_bm(arrays)
    K = bm.shape[1]
    risk = bm.mean(1)
    groups = min(subsets, K)
    size = K // groups
    stability = [select_min_risk(bm[:, j * size:(j + 1) * size].mean(1), baseline) for j in range(groups)]
    iu = np.triu_indices(K, 1)
    pairs = arrays["ref_ref_bm"]
    return {"disagreement_bm": float(pairs.sum(-1)[iu].mean()),
            "disagreement_bm0": float(pairs[..., 0][iu].mean()),
            "disagreement_bm1": float(pairs[..., 1][iu].mean()),
            "decision_margin": float(risk[baseline] - risk[chosen]),
            "selection_stability": float(np.mean([s == chosen for s in stability])),
            "cleaning_delta_beta0": float(arrays["raw_mean_betti"][0] - arrays["cand_betti"][baseline, 0]),
            "cleaning_delta_beta1": float(arrays["raw_mean_betti"][1] - arrays["cand_betti"][baseline, 1]),
            "cleaning_delta_area": float(arrays["raw_mean_area"] - arrays["cand_area"][baseline]),
            "mbr_changed": int(chosen != baseline)}
