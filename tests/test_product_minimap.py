import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mower_pov.cases.coverage_v2 import TargetGrid
from mower_pov.contracts import CutState, Terrain


def test_cut_history_reveals_only_elapsed_first_cuts_on_target_cells():
    from product_minimap import CoverageHistory, MapProjection

    grid = TargetGrid(.01, np.array([-.005, .005, .015, .025]), np.array([.005]),
                      np.array([[True, True, False, True]]), "target")
    terrain = Terrain(np.zeros((1, 4)), np.array([-.01, 0.]), .01,
                      np.ones((1, 4), dtype=bool), (0., 0., 0., 0.))
    state = CutState(np.array([[1., 2., 0., np.inf]]), .045, np.empty(0),
                     np.empty((0, 2)), np.empty(0), np.empty((0, 2)), 0.)
    history = CoverageHistory(grid, terrain, state, MapProjection(100., (1., 1.)), (4, 2))

    fraction, pixels, _ = history.advance(.99)
    assert fraction == 0
    assert pixels.size == 0

    fraction, pixels, strength = history.advance(1.)
    assert fraction == pytest.approx(1 / 3)
    np.testing.assert_array_equal(pixels, [0])
    np.testing.assert_array_equal(strength, [1.])

    fraction, pixels, _ = history.advance(1.99)
    assert fraction == pytest.approx(1 / 3)
    assert pixels.size == 0

    fraction, pixels, _ = history.advance(2.)
    assert fraction == pytest.approx(2 / 3)
    np.testing.assert_array_equal(pixels, [1])


@pytest.mark.parametrize(("yaw_rad", "nose"), [
    (0., (18., 20.)), (np.pi / 2, (10., 12.)),
    (np.pi, (2., 20.)), (-np.pi / 2, (10., 28.)),
])
def test_mower_nose_matches_y_up_world_heading_on_north_up_map(yaw_rad, nose):
    from product_minimap import mower_marker

    np.testing.assert_allclose(mower_marker((10., 20.), yaw_rad)[0], nose, atol=1e-12)
