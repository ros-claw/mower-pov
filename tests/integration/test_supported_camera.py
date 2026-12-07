import os
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest


def test_onboard_camera_stays_fixed_to_chassis_on_dock_and_ramp(tmp_path):
    blender = os.environ.get("MOWER_BLENDER") or shutil.which("blender")
    if blender is None:
        pytest.skip("Blender unavailable. Set MOWER_BLENDER to verify the mounted camera.")
    src = Path(__file__).resolve().parents[2] / "src"
    script = tmp_path / "check_supported_camera.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(src)!r})
        from types import SimpleNamespace

        import bpy
        import numpy as np

        from mower_pov.camera import camera_mount
        from mower_pov.config import load_config
        from mower_pov.contracts import Terrain
        from mower_pov.motion import trajectory_from_path
        from mower_pov.rendering.blender_camera import blender_camera_matrix, mount_camera
        from mower_pov.rendering.blender_product import make_product
        from mower_pov.rendering.blender_scene import SceneReplay

        terrain = Terrain(np.zeros((4, 4)), np.array([-2., -2.]), 1.,
                          np.ones((4, 4), dtype=bool), (3., 3., 4., 4.))
        time = np.array([0., 1., 2.])
        xy = np.array([[0., 0.], [-.30, 0.], [-.56, 0.]])
        zero = np.zeros(len(time))
        for profile, radius in (("u09-presentation-280", .14), ("u08-research-408", .204)):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            config = load_config("configs/smoke.toml", {{"mower.blade_radius_m": radius}})
            trajectory = trajectory_from_path(config, terrain, time, xy, zero, -.26 * np.ones(len(time)),
                                              zero, np.zeros(len(time), dtype=bool))
            bundle = SimpleNamespace(resolved_config=config, trajectory=trajectory, terrain=terrain,
                                     story=SimpleNamespace(rotor_fraction=zero), manifest={{"identity": {{}}}})
            product = {{"vehicle_profile_id": profile, "dock_pose": (0., 0., 0.),
                       "undock_s": 0., "charging_start_s": 3.}}
            chassis, product_replay = make_product(bpy, scene, bundle, product)
            camera = mount_camera(scene, config)
            grass = SimpleNamespace(apply=lambda time: None)
            replay = SceneReplay(bundle, scene, camera, chassis, grass, [], product=product_replay)
            expected = blender_camera_matrix(camera_mount(config))

            for frame in (30, 0, 60, 15, 30):
                replay.apply(frame)
                bpy.context.view_layer.update()
                body = np.asarray(chassis.matrix_world)
                if profile == "u09-presentation-280":
                    if frame == 0:
                        assert abs(body[2, 3] - .012) < 1e-5
                    if frame == 30:
                        assert abs(body[2, 0]) > .02
                else:
                    assert abs(body[2, 3]) < 1e-6
                np.testing.assert_allclose(np.linalg.solve(body, np.asarray(camera.matrix_world)),
                                           expected, atol=1e-6)
    """))
    result = subprocess.run(
        [str(blender), "-b", "-t", "4", "--python-exit-code", "1", "--python", str(script)],
        text=True, capture_output=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
