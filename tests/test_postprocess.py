import numpy as np

from topo_consensus.fusion import staple
from topo_consensus.postprocess import apply_operation, baseline_name, candidate_set
from topo_consensus.topology import betti_numbers


def test_component_removal_and_closing():
    m = np.zeros((20, 20), bool)
    m[2:4, 2:4] = True
    m[10:18, 10:18] = True
    assert apply_operation(m, "remove10").sum() == 64
    gap = np.zeros((9, 9), bool)
    gap[3:6, 1:8] = True
    gap[3:6, 4] = False
    assert betti_numbers(gap) == (2, 0)
    closed = apply_operation(gap, "close1")
    assert closed[4, 4] and betti_numbers(closed) == (1, 0)


def test_candidate_set():
    mean = np.random.default_rng(0).random((32, 48))
    names = [n for n, _ in candidate_set(mean, "remove30_close1")]
    assert len(names) == 15 and baseline_name("remove30_close1") in names
    names = [n for n, _ in candidate_set(mean, "remove100")]
    assert len(names) == 11 and baseline_name("remove100") in names
    assert names[:3] == ["thr0.3_none", "thr0.3_remove100", "thr0.4_none"]


def test_staple():
    m = np.zeros((20, 20), bool)
    m[5:15, 8:12] = True
    assert np.array_equal(staple([m, m, m, m]) >= 0.5, m)
    a = np.zeros((10, 10), bool)
    a[2:8, 2:8] = True
    b = a.copy()
    b[2, 2:8] = False
    c = a.copy()
    c[8, 2:8] = True
    fused = staple([a, b, c]) >= 0.5
    assert fused[2, 4] and not fused[8, 4]
    assert not (staple([np.zeros((5, 5), bool)] * 3) >= 0.5).any()
    assert (staple([np.ones((5, 5), bool)] * 3) >= 0.5).all()
