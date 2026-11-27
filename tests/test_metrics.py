import importlib.util

import numpy as np
import pytest
from scipy import ndimage as ndi

from topo_consensus.metrics import betti_matching_errors, betti_number_errors, cldice, dice, feature_coverage
from topo_consensus.topology import betti_numbers

requires_betti_matching = pytest.mark.skipif(importlib.util.find_spec("betti_matching") is None,
                                             reason="Betti-Matching-3D is not installed")


def line(broken=False):
    m = np.zeros((20, 40), bool)
    m[9:12, 2:38] = True
    if broken:
        m[9:12, 18:22] = False
    return m


def smooth(seed, H=64, W=72, sigma=2.0):
    f = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal((H, W)), sigma)
    return 1.0 / (1.0 + np.exp(-f / f.std() * 3.0))


def test_dice():
    m = line()
    assert dice(m, m) == 1.0
    assert dice(np.zeros_like(m), np.zeros_like(m)) == 1.0
    assert dice(m, np.zeros_like(m)) == 0.0
    a = np.zeros((4, 4), bool)
    a[:2] = True
    b = np.zeros((4, 4), bool)
    b[1:3] = True
    assert dice(a, b) == pytest.approx(0.5)


def test_cldice():
    m = line()
    assert cldice(m, m) == pytest.approx(1.0)
    assert cldice(np.zeros_like(m), np.zeros_like(m)) == 1.0
    assert cldice(m, np.zeros_like(m)) == 0.0
    assert 0.0 < cldice(line(broken=True), m) < 1.0


def test_boolean_masks_with_byte_255():
    m = line()
    odd = (m.astype(np.uint8) * 255).view(bool)
    assert cldice(odd, m) == pytest.approx(1.0)
    assert dice(odd, m) == 1.0
    assert betti_number_errors(odd, m) == (0, 0)


def test_betti_number_errors():
    assert betti_number_errors(line(broken=True), line()) == (1, 0)


def errors(pred, target):
    return tuple(int(x) for x in betti_matching_errors([pred], [target])[0])


@requires_betti_matching
@pytest.mark.parametrize("seed", range(6))
def test_dual_construction_bar_counts(seed):
    import betti_matching

    m = smooth(seed) >= 0.55
    r = betti_matching.compute_barcode([np.ascontiguousarray(np.pad(m, 1).astype(np.float64))])[0]
    b0, b1 = betti_numbers(m)
    assert list(r.num_pairs)[:2] == [b1, b0]


@requires_betti_matching
def test_identical_masks():
    assert errors(line(), line()) == (0, 0)
    r = smooth(3) >= 0.5
    assert errors(r, r) == (0, 0)
    z = np.zeros((10, 10), bool)
    assert errors(z, z) == (0, 0)


@requires_betti_matching
def test_broken_line_and_filled_hole():
    assert errors(line(broken=True), line()) == (1, 0)
    filled = np.zeros((12, 12), bool)
    filled[2:10, 2:10] = True
    ring = filled.copy()
    ring[4:8, 4:8] = False
    assert errors(ring, filled) == (0, 1)


@requires_betti_matching
def test_empty_prediction():
    g = np.zeros((10, 10), bool)
    g[2:5, 2:5] = True
    assert errors(np.zeros_like(g), g)[0] == 1


@requires_betti_matching
def test_location_matters():
    p = np.zeros((20, 40), bool)
    g = np.zeros((20, 40), bool)
    p[2:6, 2:6] = True
    p[2:6, 15:19] = True
    g[2:6, 2:6] = True
    g[12:16, 30:34] = True
    assert betti_number_errors(p, g)[0] == 0
    assert errors(p, g)[0] >= 1
    single_p = np.zeros((20, 40), bool)
    single_g = np.zeros((20, 40), bool)
    single_p[2:6, 2:6] = True
    single_g[12:16, 30:34] = True
    assert errors(single_p, single_g) == (2, 0)


@requires_betti_matching
def test_component_touching_the_border():
    g = np.zeros((16, 16), bool)
    g[3:13, 0:3] = True
    g[6:9, 8:12] = True
    assert errors(g, g) == (0, 0)
    p = g.copy()
    p[3:13, 0:3] = False
    assert errors(p, g) == (1, 0)


@requires_betti_matching
def test_single_pixel_hole():
    g = np.zeros((9, 9), bool)
    g[2:7, 2:7] = True
    g[4, 4] = False
    filled = g.copy()
    filled[4, 4] = True
    assert errors(filled, g) == (0, 1)


@requires_betti_matching
def test_diagonal_line_is_connected():
    g = np.eye(16, dtype=bool)
    p = g.copy()
    p[8, 8] = False
    assert errors(g, g) == (0, 0)
    assert errors(p, g)[0] == 1


@requires_betti_matching
def test_chunking_does_not_change_results():
    preds = [smooth(t) >= e for t in range(6) for e in (0.4, 0.6)] + [np.zeros((64, 72), bool)]
    targets = [smooth(100 + i % 3) >= 0.5 for i in range(len(preds))]
    full = betti_matching_errors(preds, targets, chunk=len(preds))
    for chunk in (1, 3, 16):
        assert np.array_equal(betti_matching_errors(preds, targets, chunk=chunk), full)


@requires_betti_matching
def test_feature_coverage():
    g = np.zeros((24, 40), bool)
    g[3:6, 2:20] = True
    g[10:20, 24:36] = True
    g[13:17, 27:33] = False
    without_bar = g.copy()
    without_bar[3:6, 2:20] = False
    filled = g.copy()
    filled[13:17, 27:33] = True
    cov = feature_coverage([g, without_bar, filled, np.zeros_like(g)], g)
    dims = [f[0] for f in cov["features"]]
    assert sorted(dims) == [0, 0, 1]
    m = cov["matched"]
    assert m[0].all()
    assert m[1].sum() == 2
    assert m[2][[d == 0 for d in dims]].all() and not m[2][[d == 1 for d in dims]].any()
    assert not m[3].any()


@requires_betti_matching
def test_feature_coverage_of_an_empty_annotation():
    cov = feature_coverage([line()], np.zeros((20, 40), bool))
    assert cov["features"] == [] and cov["matched"].shape == (1, 0)
