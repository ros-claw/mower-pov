"""Exercise the real Blender builders without requiring production replay data."""

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest


def test_morning_cottage_and_orchard_stay_outside_the_lawn(tmp_path):
    blender = os.environ.get("MOWER_BLENDER") or shutil.which("blender")
    if blender is None:
        pytest.skip("Set MOWER_BLENDER to verify morning scenery")
    script = tmp_path / "morning.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(Path("src").resolve())!r})
        import bpy
        import numpy as np

        from mower_pov.rendering.blender_hero_garden import make_garden_edges
        from mower_pov.rendering.blender_hero import _flat_surface
        from mower_pov.rendering.blender_house import assets_for_house
        from mower_pov.rendering.blender_scene import material

        bpy.ops.wm.read_factory_settings(use_empty=True)
        base = material(bpy, 'ground', (.22, .19, .11))
        plants = make_garden_edges(
            bpy, (-3.40, 3.25, -1.95, 1.91), 0., np.random.default_rng(83), [base],
            assets_for_house()[0], base, base, lambda *args: _flat_surface(bpy, *args), morning=True,
        )
        for plant in plants:
            plant.apply(10.5)
            x, y, z = plant.reference.T
            assert not np.any((abs(x) < 2.96) & (abs(y) < 1.36) & (z < .5)), plant.mesh.name
            north = (2.33 < y) & (y < 3.25) & (.29 < x) & (x < 1.)
            south = (-3.12 < y) & (y < -2.32) & (-.70 < x) & (x < .60)
            assert not np.any((north | south) & (z < .56)), plant.mesh.name
        bpy.context.view_layer.update()
        house = bpy.data.objects["Cottage facade anchor"]
        corners = np.array([tuple(child.matrix_world @ point.co) for child in house.children
                            if child.type == "MESH" for point in child.data.vertices])
        assert corners[:, 0].min() > 4.
        assert corners[:, 2].max() > 3.1  # Roof must extend above the old flat fascia.
        assert corners[:, 0].max() > 7.   # Give the house depth on the final overhead reveal.
    """))
    result = subprocess.run([blender, "-b", "-t", "3", "--python-exit-code", "1", "-P", str(script)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=80)
    assert result.returncode == 0, result.stdout


def test_cedar_box_respects_registered_obstacle_and_ground_height(tmp_path):
    blender = os.environ.get("MOWER_BLENDER") or shutil.which("blender")
    if blender is None:
        pytest.skip("Set MOWER_BLENDER to verify morning scenery")
    script = tmp_path / "planter.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(Path("src").resolve())!r})
        import bpy
        import numpy as np
        from mower_pov.rendering import blender_morning
        from mower_pov.rendering.blender_scene import material

        bpy.ops.wm.read_factory_settings(use_empty=True)
        rect = np.array([[-.98, -.1], [-.58, -.1], [-.58, .16], [-.98, .16]])
        soil = material(bpy, "soil", (.1, .08, .04))
        height = blender_morning.cedar_planter(bpy, rect, .05, soil)
        bpy.context.view_layer.update()
        points = np.array([tuple(ob.matrix_world @ v.co) for ob in bpy.data.objects
                           if ob.type == "MESH" for v in ob.data.vertices])
        np.testing.assert_allclose(points.min(axis=0), [-.98, -.1, .05], atol=.0001)
        np.testing.assert_allclose(points.max(axis=0), [-.58, .16, .342], atol=.0001)
        assert abs(.05 + height - points[:, 2].max()) < .002

        from mower_pov.rendering.blender_scene import _flowers

        plant = _flowers(bpy, np.random.default_rng(99), [((-.78, .03, .342), .17, "cosmos")])
        plant.apply(9.)
        flower = [plant.mesh.materials[p.material_index].diffuse_color for p in plant.mesh.polygons]
        assert any(r > .48 and g < .18 and b < .18 for r, g, b, _ in flower)
        # The flower stem stays rooted on the identical soil plane.
        roots = np.array([tuple(p.co) for p in plant.mesh.vertices[:6]])
        np.testing.assert_allclose(roots.mean(axis=0), [-.78, .03, .342], atol=.0001)
    """))
    result = subprocess.run([blender, "-b", "-t", "3", "--python-exit-code", "1", "-P", str(script)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    assert result.returncode == 0, result.stdout
