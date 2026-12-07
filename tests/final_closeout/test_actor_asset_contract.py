"""Tests of the dog source lock and Blender-evaluated groom attachment."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/mower_pov/rendering/blender_dog.py"
LOCK = ROOT / "assets/animals/dog/assets.lock.json"


def test_dog_source_lock_rejects_corrupt_or_ineligible_assets(tmp_path):
    from mower_pov.final_closeout.actor_asset import validate_actor_asset

    contract = json.loads(LOCK.read_text())
    assert validate_actor_asset(SOURCE, contract).passed
    for patch, issue in (
        ({"units": "cm"}, "scale"),
        ({"meters_per_unit": 0.01}, "scale"),
        ({"bones": {}}, "skeleton"),
        ({"source": ""}, "provenance"),
        ({"license": "CC-BY-ND-4.0"}, "license"),
        ({"redistributable": False}, "license"),
        ({"bounds_m": [[-2, -.1, 0], [.48, .1, .59]]}, "envelope"),
        ({"textures": [{"file": "missing.png", "sha256": "0" * 64}]}, "texture"),
    ):
        audit = validate_actor_asset(SOURCE, {**contract, **patch})
        assert not audit.passed
        assert any(issue in message for message in audit.issues), audit.issues
    changed = tmp_path / SOURCE.name
    changed.write_bytes(SOURCE.read_bytes() + b"\n")
    assert any("sha256" in issue for issue in validate_actor_asset(changed, contract).issues)


def test_dog_hair_roots_follow_the_deformed_skin(tmp_path):
    blender = os.environ.get("MOWER_BLENDER") or shutil.which("blender")
    if blender is None:
        pytest.skip("Blender unavailable. Set MOWER_BLENDER to check attachment")
    script = tmp_path / "check_api.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ROOT / "src")!r})
        import bpy
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        import numpy as np
        from mower_pov.actors.gait import DOG_WALK_LEGS
        from mower_pov.contracts import Terrain
        from mower_pov.final_closeout.actor_contact import ActorAsset, SupportProvider, bake_actor_motion, review_dog_track
        from mower_pov.rendering.blender_dog import make_dog

        terrain = Terrain(np.zeros((100, 120)), np.array([-6., -5.]), .1,
                          np.ones((100, 120), dtype=bool), (50., 50., 51., 51.))
        dog = make_dog(bpy, 42)
        assert getattr(dog, "groom", None) is not None, "the dog needs attached hair curves"
        assert dog.groom.type == 'CURVES' and len(dog.groom.data.curves) >= 32000
        assert sum(v.value for v in dog.groom.data.attributes["groom_guide"].data) >= 100

        playback = bake_actor_motion(ActorAsset('dog', groom_binding_digest=dog.groom_binding_digest),
                                     review_dog_track(), SupportProvider(terrain), 42)

        rest = np.array([tuple(v.co) for v in dog.surface.data.vertices])
        edges = np.array([tuple(e.vertices) for e in dog.surface.data.edges])
        centers = rest[edges].mean(axis=1)
        rest_length = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
        x, y, z = centers.T
        torso = ((np.abs(x) < .18) & (np.abs(y) < .04) & (z > .215) & (z < .326)
                 & (rest_length > .002))
        assert torso.sum() > 100
        first_roots = None
        for time in (2.80, 4.15, 8.10, 2.80):
            pose = playback.evaluate(time)
            dog.apply(pose)
            bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            skin = BVHTree.FromObject(dog.surface, depsgraph)
            hair = dog.groom.evaluated_get(depsgraph)
            roots = [hair.data.curves[i].points[0].position.copy()
                     for i in range(0, len(hair.data.curves), 97)]
            assert max(skin.find_nearest(root)[3] for root in roots) < .0005
            evaluated = dog.surface.evaluated_get(depsgraph)
            skin_points = np.array([tuple(v.co) for v in evaluated.data.vertices])
            torso_lengths = np.linalg.norm(skin_points[edges[torso, 1]] - skin_points[edges[torso, 0]], axis=1)
            ratio = torso_lengths / rest_length[torso]
            lo, hi = np.quantile(ratio, [.05, .95])
            assert .92 < lo <= hi < 1.08, (time, lo, hi)
            if first_roots is None:
                first_roots = roots
            elif time == 2.80:
                assert roots == first_roots
            else:
                assert max((p - q).length for p, q in zip(roots, first_roots)) > .03
            anchors = dog.paw_anchors()
            for name, anchor in anchors.items():
                if pose.legs[name].planted:
                    assert (anchor - Vector(pose.legs[name].foot_world)).length < 1e-6
            for spec in DOG_WALK_LEGS:
                target = pose.legs[spec.name]
                upper = dog.rig.pose.bones[spec.name + '.upper']
                lower = dog.rig.pose.bones[spec.name + '.lower']
                assert (upper.head - Vector(target.hip)).length < 1e-6
                assert (lower.head - Vector(target.knee)).length < 1e-6
                if target.hock is None:
                    assert (lower.tail - Vector(target.ankle)).length < 1e-6
                else:
                    joint = dog.rig.pose.bones[spec.name + '.hock']
                    assert (lower.tail - Vector(target.hock)).length < 1e-6
                    assert (joint.tail - Vector(target.ankle)).length < 1e-6
    """))
    result = subprocess.run([
        blender, "-b", "-t", "4", "--python-exit-code", "1", "--python", str(script),
    ], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
