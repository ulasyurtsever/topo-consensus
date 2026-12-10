import importlib.util

import numpy as np
import pandas as pd
import pytest

from topo_consensus.consensus import image_consensus, loss_matrices, stored_losses
from topo_consensus.controls import cross_model_choices
from topo_consensus.selection import choose, select_min_risk
from topo_consensus.settings import (candidate_roles, choose_cleaning, choose_fixed_candidate, fit_energy_weights,
                                     fixed_candidate_index)
from topo_consensus.statistics import (associations, bootstrap_mean, cross_model_tables, holm, joint_class,
                                       overlap_violations)


def test_ties_prefer_the_baseline():
    assert select_min_risk(np.array([1.0, 0.5, 0.5, 2.0]), baseline=2) == 2
    assert select_min_risk(np.array([1.0, 0.5, 0.5, 2.0]), baseline=0) == 1
    assert select_min_risk(np.array([0.2, 0.5]), baseline=1) == 0


@pytest.mark.skipif(importlib.util.find_spec("betti_matching") is None, reason="Betti-Matching-3D is not installed")
def test_cross_model_choices_with_own_samples_match_the_main_rules():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:40, :48]
    structure = ((np.abs(yy - 20) < 2) | (np.abs(xx - 24) < 2) | (np.abs(yy - xx) < 2)).astype(float)
    probs = np.clip(structure[None] * rng.uniform(0.3, 1.0, (6, 40, 48)) + rng.uniform(0.0, 0.45, (6, 40, 48)), 0, 1)
    arrays, _ = image_consensus(probs, "remove10", "remove10")
    r = cross_model_choices(probs, probs, "remove10", "remove10")
    expected = choose(arrays, None, (1.0, 1.0))
    assert r["names"] == [str(x) for x in arrays["names"]] and r["baseline"] == int(arrays["baseline"])
    assert np.array_equal(r["cand_ref_bm"], arrays["cand_ref_bm"])
    assert r["choices"].keys() == {k for k in expected if k.startswith("mbr_")}
    for rule, j in r["choices"].items():
        assert expected[rule] == ("candidate", j)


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


def test_cross_model_tables_flags_and_differences():
    # (seed, reference seed) -> image -> (selected, gain in BM_0, gain in BM_1, Dice, clDice); the baseline is
    # candidate 0 with Dice 0.80 and clDice 0.70 on every image
    choices = {(1, 1): {"a": (0, 0, 0, .80, .70), "b": (1, 1, 0, .79, .70), "c": (0, 0, 0, .80, .70),
                        "d": (0, 0, 0, .80, .70)},
               (1, 2): {"a": (2, 2, 1, .80, .71), "b": (1, 1, 0, .79, .70), "c": (3, 2, 0, .80, .694),
                        "d": (0, 0, 0, .80, .70)},
               (2, 2): {"a": (0, 0, 0, .80, .70), "b": (0, 0, 0, .80, .70), "c": (1, .5, 0, .81, .70),
                        "d": (0, 0, 0, .80, .70)},
               (2, 1): {"a": (0, 0, 0, .80, .70), "b": (2, -1, 0, .80, .70), "c": (1, .5, 0, .81, .70),
                        "d": (1, 0, 1.5, .796, .70)}}
    sources = {"a": "s1", "b": "s1", "c": "s2", "d": "s3"}

    def row(seed, refs, image, rule, v):
        selected, g0, g1, dice, cldice = v
        return {"dataset": "toy", "generator": "diffusion", "seed": seed, "image_id": image, "source": sources[image],
                "references": f"seed{refs}", "rule": rule, "kind": "candidate", "selected": selected,
                "gain_bm": g0 + g1, "gain_bm0": g0, "gain_bm1": g1, "dice": dice, "cldice": cldice,
                "diff_dice": dice - .80, "diff_cldice": cldice - .70}

    d = pd.DataFrame([row(s, s, i, "baseline", (0, 0, 0, .80, .70)) for s in (1, 2) for i in sources]
                     + [row(s, s, i, "mbr_bm", choices[(s, s)][i]) for s in (1, 2) for i in sources])
    d = d.drop(columns="references")
    x = pd.DataFrame([row(s, t, i, "mbr_bm", choices[(s, t)][i]) for s, t in ((1, 2), (2, 1)) for i in sources])
    summary, differences = cross_model_tables(x, d, "primary", 200, 0.005)
    s = summary.set_index(["seed", "references"])
    assert s.loc[(1, "seed2"), ["gain_bm", "gain_bm0", "gain_bm1", "changed", "violated"]].tolist() == \
        pytest.approx([1.5, 1.25, 0.25, 0.75, 0.5])
    assert s.loc[(2, "seed1"), ["gain_bm", "changed", "violated"]].tolist() == pytest.approx([0.25, 0.75, 0.0])
    own = s.loc[[(1, "seed1"), (2, "seed2")], "violated"].mean()
    v = overlap_violations(d, "primary", 0.005).set_index("rule")
    assert own == pytest.approx(0.125) and v.loc["mbr_bm", "violation_fraction"] == pytest.approx(0.125)
    diff = {(r.seed, r.references): r.difference for r in differences.itertuples(index=False)}
    assert diff[(1, "seed2")] == pytest.approx(1.25) and diff[(2, "seed1")] == pytest.approx(0.125)
    assert diff[("mean", "other")] == pytest.approx(0.6875)
