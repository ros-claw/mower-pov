import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest


def test_terrier_curls_toes_after_liftoff_and_reaches_before_touchdown(tmp_path):
    blender = os.environ.get("MOWER_BLENDER") or shutil.which("blender")
    if blender is None:
        pytest.skip("Blender unavailable. Set MOWER_BLENDER to verify dog animation.")
    script = tmp_path / "check_toes.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(Path('src').resolve())!r})
        import bpy
        import numpy as np
        from mower_pov.actors.gait import evaluate_dog
        from mower_pov.config import load_config
        from mower_pov.rendering.blender_dog import make_dog
        from mower_pov.terrain import build_terrain

        dog = make_dog(bpy, 42, legacy=True)
        terrain = build_terrain(load_config('configs/backyard.toml'))
        samples = [evaluate_dog(time, terrain) for time in np.linspace(18., 19., 240)]
        leg = 'front_right'
        for distance, toe_height in ((.18, (0., 0.)), (.29, (-.030, -.009)),
                                     (.38, (.001, .012)), (.44, (0., 0.))):
            gait = min(samples, key=lambda pose: abs(pose.root.distance - distance))
            dog.apply(gait)
            bpy.context.view_layer.update()
            paw = dog.rig.pose.bones[leg + '.paw']
            height = (paw.tail - paw.head).z
            assert toe_height[0] - 1e-6 <= height <= toe_height[1] + 1e-6, (distance, height)
            np.testing.assert_allclose(paw.head, gait.legs[leg].ankle, atol=1e-6)
    """))
    result = subprocess.run([str(blender), "-b", "-t", "4", "--python-exit-code", "1", "--python", str(script)],
                            text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
