import numpy as np
import pytest

from topo_consensus.topology import betti_numbers, crossing_count, persistence_diagram


def ring():
    m = np.zeros((9, 9), bool)
    m[2:7, 2:7] = True
    m[3:6, 3:6] = False
    return m


def test_known_shapes():
    assert betti_numbers(np.zeros((10, 10), bool)) == (0, 0)
    assert betti_numbers(np.ones((10, 10), bool)) == (1, 0)
    assert betti_numbers(ring()) == (1, 1)
    two = np.zeros((10, 10), bool)
    two[1:3, 1:3] = True
    two[6:9, 6:9] = True
    assert betti_numbers(two) == (2, 0)


def test_foreground_is_8_connected():
    m = np.zeros((4, 4), bool)
    m[1, 1] = m[2, 2] = True
    assert betti_numbers(m) == (1, 0)
    assert betti_numbers(np.eye(12, dtype=bool)) == (1, 0)


def test_background_is_4_connected():
    m = ring()
    m[2, 2] = False
    assert betti_numbers(m) == (1, 1)


def test_crossing_counts_of_a_binary_map():
    m = np.zeros((20, 30), bool)
    m[2:11, 2:16] = True
    m[4:7, 4:7] = False
    m[4:7, 10:13] = False
    m[14:17, 2:5] = True
    m[14:17, 20:25] = True
    assert betti_numbers(m) == (3, 2)
    d = persistence_diagram(m.astype(float))
    assert crossing_count(d, dim=0) == pytest.approx(2.0)
    assert crossing_count(d, dim=1) == pytest.approx(2.0)


def test_crossing_counts_of_an_empty_map():
    d = persistence_diagram(np.zeros((8, 8)))
    assert crossing_count(d, dim=0) == 0.0
    assert crossing_count(d, dim=1) == 0.0
