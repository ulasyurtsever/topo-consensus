import numpy as np
import pandas as pd
import pytest

from topo_consensus.consensus import loss_matrices, stored_losses
from topo_consensus.selection import select_min_risk
from topo_consensus.settings import (candidate_roles, choose_cleaning, choose_fixed_candidate, fit_energy_weights,
                                     fixed_candidate_index)
from topo_consensus.statistics import associations, bootstrap_mean, holm, joint_class


def test_ties_prefer_the_baseline():
    assert select_min_risk(np.array([1.0, 0.5, 0.5, 2.0]), baseline=2) == 2
    assert select_min_risk(np.array([1.0, 0.5, 0.5, 2.0]), baseline=0) == 1
    assert select_min_risk(np.array([0.2, 0.5]), baseline=1) == 0


def test_loss_matrices():
    a = np.zeros((10, 10), bool)
    a[2:8, 4:6] = True
    b = a.copy()
    b[4:6, 4:6] = False
    L = loss_matrices([a, b], [a, a, b])
    assert L["count"].shape == (2, 3)
    assert L["count"][0, 0] == 0 and L["count"][0, 2] == 1
    assert L["dice"][0, 0] == pytest.approx(0.0) and L["hamming"][1, 2] == 0
    assert L["hamming"][0, 2] == 4 and L["hamming"].dtype.kind == "i"
    assert L["euler"][0, 2] == 1.0


def test_hamming_ties_are_exact():
    # Over three references the two candidates differ by (3, 4, 5) and (5, 4, 3) pixels. The totals are equal, so
    # the risks tie exactly and the baseline is kept; float32 fractions of a 384 x 544 image can separate them.
    h, w = 384, 544
    ref = np.zeros((h, w), bool)
    ref[100:110, 100:400] = True
    r1 = ref.copy()
    r1[100, 100] = False
    r2 = r1.copy()
    r2[100, 101] = False
    base, other = ref.copy(), ref.copy()
    base[200, 200:203] = True
    other[300, 200:203] = True
    other[100, 100:102] = False
    losses = stored_losses(loss_matrices([other, base], [ref, r1, r2]))["hamming"]
    assert losses.tolist() == [[5, 4, 3], [3, 4, 5]]
    risk = losses.mean(1)
    assert risk[0] == risk[1]
    assert select_min_risk(risk, baseline=1) == 1


def test_candidate_roles():
    assert candidate_roles("thr0.5_remove30_close1", "remove30_close1") == [(0.5, 0.5, 0, "c_m")]
    assert candidate_roles("thr0.5_remove100", "remove100") == [(0.5, 0.5, 0, "c_m"), (0.5, 0.5, 0, "remove100")]
    assert candidate_roles("thr0.4_none", "remove100") == [(0.4, 0.4, 0, "uncleaned")]
    assert candidate_roles("hyst0.3-0.6_remove100", "remove100") == [(0.3, 0.6, 1, "c_m")]
    names = ["thr0.5_none", "thr0.5_remove100", "hyst0.3-0.6_remove100"]
    assert fixed_candidate_index(names, "remove100", (0.3, 0.6, 1, "c_m")) == 2
    assert fixed_candidate_index(names, "remove100", None) is None
    with pytest.raises(ValueError):
        fixed_candidate_index(names, "remove100", (0.6, 0.6, 0, "c_m"))


def test_fixed_candidate_respects_the_overlap_tolerance():
    names = ["thr0.5_none", "thr0.5_c", "thr0.6_none"]
    model = {"names": names, "baseline": 1, "aggregate_operation": "c",
             "cand_bm": np.array([[3.0, 4.0, 1.0], [3.0, 4.0, 1.0]]),
             "cand_dice": np.array([[0.80, 0.80, 0.70], [0.80, 0.80, 0.70]]),
             "cand_cldice": np.array([[0.80, 0.80, 0.80], [0.80, 0.80, 0.80]])}
    assert choose_fixed_candidate([model], 0.005) == (0.5, 0.5, 0, "uncleaned")


def test_cleaning_choice_breaks_ties_alphabetically():
    ops = ["remove10", "close1"]
    mean_errors = np.array([[1.0, 1.0], [2.0, 2.0]])
    sample_errors = np.array([[[1.0, 3.0], [1.0, 1.0]], [[1.0, 1.0], [2.0, 2.0]]])
    assert choose_cleaning(mean_errors, sample_errors, ops) == ("close1", "close1")


def test_energy_weights_match_the_target_moments():
    rng = np.random.default_rng(0)
    crossing = rng.normal(5.0, 1.0, size=(40, 32, 2))
    label_betti = np.tile([5.5, 4.5], (40, 1))
    w = fit_energy_weights(crossing, label_betti, penalty=0.0)
    tilt = np.exp(-(crossing @ w))
    tilt /= tilt.sum(1, keepdims=True)
    moments = (tilt[..., None] * crossing).sum(1).mean(0)
    assert np.allclose(moments, [4.5, 4.5], atol=1e-3)


def test_equal_selection_losses_share_a_rank():
    # G - D equals 1/3 on three images, reached through different seed values; the ranks must tie.
    rows = []
    for image, (g, d) in enumerate([((1, 0, 0), (0, 0, 0)), ((1, 1, 1), (0, 1, 1)), ((2, 2, 2), (1, 2, 2)),
                                    ((0, 0, 0), (0, 0, 0)), ((3, 3, 3), (0, 1, 2))]):
        for seed in range(3):
            rows.append({"dataset": "x", "generator": "diffusion", "seed": seed + 1, "image_id": str(image),
                         "source": str(image), "available_gain": float(g[seed]), "realized_gain": float(d[seed]),
                         "disagreement_bm": float(image), "mbr_changed": 0})
    a = associations(pd.DataFrame(rows), "primary").set_index(["variable", "statistic"])
    from scipy import stats
    exact = stats.spearmanr([0, 1, 2, 3, 4], [1, 1, 1, 0, 3]).statistic
    assert a.loc[("disagreement_bm", "selection_loss"), "value"] == pytest.approx(exact, abs=1e-15)


def test_bootstrap_and_holm():
    b = bootstrap_mean(pd.Series([1.0, 1.0, 3.0, 3.0]), pd.Series(["a", "a", "b", "b"]), n_boot=2000)
    assert b["mean"] == 2.0 and 1.0 <= b["lo"] <= 2.0 <= b["hi"] <= 3.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_joint_classes():
    row = {"gain_bm_lo": 0.1, "gain_bm_hi": 0.5, "diff_dice_lo": -0.001, "diff_dice_hi": 0.01,
           "diff_cldice_lo": 0.0, "diff_cldice_hi": 0.01}
    assert joint_class(row, 0.005) == "improvement"
    assert joint_class({**row, "diff_dice_lo": -0.03, "diff_dice_hi": -0.01}, 0.005) == "trade_off"
    assert joint_class({**row, "diff_dice_lo": -0.03, "diff_dice_hi": 0.0}, 0.005) == "inconclusive_overlap"
    assert joint_class({**row, "gain_bm_lo": -0.5, "gain_bm_hi": -0.1}, 0.005) == "deterioration"
    assert joint_class({**row, "gain_bm_lo": -0.5, "gain_bm_hi": 0.1}, 0.005) == "inconclusive"
