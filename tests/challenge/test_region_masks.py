"""Region layers are independent and share the same world transform."""

from math import pi
from types import SimpleNamespace

import numpy as np
import pytest


def _shape(name, kind, box):
    from mower_pov.cases.contracts_v2 import RegionShape

    x0, y0, x1, y1 = box
    return RegionShape(name, kind, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _spec():
    return SimpleNamespace(
        regions=(
            _shape("floor", "drivable", (-1., -1., 2., 2.)),
            _shape("lawn", "grass", (0., 0., 2., 2.)),
            _shape("patio", "paving", (-1., 0., .5, 2.)),
            _shape("bed", "solid", (1., 1., 1.5, 1.5)),
            _shape("keepout", "cutter_forbidden", (.75, 0., 1., 1.)),
            _shape("task", "target", (0., 0., 2., 1.5)),
        ),
        transform=(2., -1., pi / 2), initial_pose=(1., .5, .2),
    )


def test_ground_and_target_layers_transform_together():
    from mower_pov.cases.regions import grass_mask, region_mask, resolve_regions, target_mask

    regions = resolve_regions(_spec())
    np.testing.assert_allclose(regions.initial_pose, (1.5, 0., pi / 2 + .2), atol=1e-14)
    points = np.array([
        [[1.8, -1.5], [1.8, -.5], [1.8, -.1]],
        [[.8, .2], [.4, .6], [1.8, 1.5]],
    ])
    np.testing.assert_array_equal(region_mask(regions, points, "drivable"), [[1, 1, 1], [1, 1, 0]])
    np.testing.assert_array_equal(grass_mask(regions, points), [[0, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(target_mask(regions, points), [[0, 0, 1], [0, 0, 0]])


def test_geometry_digest_depends_on_kind_and_is_independent_of_region_order():
    from dataclasses import replace
    from mower_pov.cases.regions import resolve_regions

    spec = _spec()
    reference = resolve_regions(spec).geometry_id
    reordered = SimpleNamespace(**vars(spec))
    reordered.regions = tuple(reversed(spec.regions))
    assert resolve_regions(reordered).geometry_id == reference
    reordered.regions = tuple(replace(shape, kind="solid") if shape.id == "patio" else shape
                              for shape in reordered.regions)
    assert resolve_regions(reordered).geometry_id != reference


@pytest.mark.parametrize("vertices", [
    ((0, 0), (2, 0), (0, 2), (2, 2), (1, 3)),  # self-intersection with nonzero algebraic area
    ((0, 0), (2, 0), (1, 0), (1, 2), (0, 2)),  # retraced adjacent edge
    ((0, 0), (2, 0), (2, 2), (0, 0)),  # repeated vertex
])
def test_polygon_validation_rejects_non_simple_rings(vertices):
    from mower_pov.cases.regions import validate_polygon

    with pytest.raises(ValueError, match="polygon"):
        validate_polygon(vertices)
