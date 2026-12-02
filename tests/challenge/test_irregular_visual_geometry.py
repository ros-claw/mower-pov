import numpy as np

from mower_pov.cases.regions import polygon_mask
from mower_pov.rendering import blender_enclosed as yard


_LAWN = np.array([[-2.9, -1.30], [1.85, -1.30], [2.55, -.95], [2.95, -.28],
                  [2.95, .70], [2.15, 1.35], [-2.40, 1.35], [-2.90, .75]])


def test_irregular_mowing_edge_shows_flush_segmented_stones_outside_lawn(monkeypatch):
    generated = {}
    monkeypatch.setattr(yard, "material", lambda *args, **kwargs: object())
    monkeypatch.setattr(yard, "mesh_object", lambda bpy, name, xyz, faces, mat:
                        generated.update({name: (np.array(xyz), faces)}))

    yard.make_stone_edging(object(), _LAWN, 0., segmented=True)

    stones = [geometry for name, geometry in generated.items() if "limestone" in name.lower()]
    assert len(stones) >= 2
    assert sum(len(faces) for _, faces in stones) >= len(_LAWN) * 3
    for points, _ in stones:
        assert not polygon_mask(points[:, :2], _LAWN).any()
        assert np.all(points[:, 2] <= .004)


def test_angle_landmarks_keep_all_hard_geometry_and_plant_roots_outside_lawn(monkeypatch):
    meshes, blossoms = [], []
    monkeypatch.setattr(yard, "material", lambda *args, **kwargs: object())
    monkeypatch.setattr(yard, "mesh_object", lambda bpy, name, xyz, faces, mat:
                        meshes.append((name, np.array(xyz))))
    monkeypatch.setattr(yard, "_flowers", lambda bpy, rng, roots: blossoms.extend(roots))

    yard.make_angled_flower_beds(object(), _LAWN, 0., np.random.default_rng(42))

    assert len([name for name, _ in meshes if "coping" in name]) == 4
    assert len(blossoms) >= 30
    all_xy = np.concatenate([*(vertices[:, :2] for _, vertices in meshes),
                             np.array([root[:2] for root, _, _ in blossoms])])
    assert not polygon_mask(all_xy, _LAWN).any()
    assert np.min(np.abs(all_xy[:, :1] - [-.06, .60])) > .50


def test_sampled_dog_world_contacts_follow_angled_route_and_rest_pose():
    from mower_pov.actors.behavior import SampledTrack
    from mower_pov.actors.gait import DOG_LEGS, evaluate_dog
    from mower_pov.contracts import Terrain

    vertices = np.array([[-.06, 2.48], [-.06, -1.95], [-1.55, -3.70]])
    xy = np.column_stack([np.interp(np.arange(0., 8.01, .01), [0., 5., 8.], axis)
                          for axis in vertices.T])
    direction = np.diff(xy, axis=0)
    extent = np.linalg.norm(direction, axis=1)
    times = np.r_[np.arange(0., 8.01, .01), 10., 20.]
    heading = np.arctan2(direction[:, 1], direction[:, 0])
    heading = np.r_[heading[0], heading, heading[-1], heading[-1]]
    distance = np.r_[0., extent.cumsum(), extent.sum(), extent.sum()]
    points = np.vstack([xy, xy[-1], xy[-1]])
    moving = np.r_[np.ones(len(xy)), 0., 0.]
    track = SampledTrack(times, np.column_stack([points, heading, distance, moving]))
    flat = Terrain(np.zeros((160, 180)), np.array([-9., -8.]), .1,
                   np.ones((160, 180), dtype=bool), (10., 10., 11., 11.))

    stopped = evaluate_dog(20., flat, track)
    np.testing.assert_allclose(stopped.root.xy, vertices[-1])
    for time in np.r_[np.linspace(4.85, 5.15, 61), 20.]:
        pose = evaluate_dog(time, flat, track)
        for leg in DOG_LEGS:
            sampled = pose.legs[leg.name]
            np.testing.assert_allclose(np.linalg.norm(np.subtract(sampled.hip, sampled.knee)), leg.upper)
            np.testing.assert_allclose(np.linalg.norm(np.subtract(sampled.knee, sampled.ankle)), leg.lower)


def test_irregular_hedgehog_visual_scale_tracks_registered_radius(monkeypatch):
    from types import SimpleNamespace
    from mower_pov.rendering import blender_hero_life as life

    body = SimpleNamespace(scale=(1., 1., 1.))
    monkeypatch.setattr(life, "_hedgehog", lambda bpy, seed: (body, object(), []))
    monkeypatch.setattr(life, "story_track", lambda bundle, actor_id: object())
    bundle = SimpleNamespace(terrain=object(), resolved_config=SimpleNamespace(seed=1),
                             manifest={"identity": {"hero_regions": [{
                                 "id": "enclosed-lawn", "polygon_xy_m": _LAWN.tolist()
                             }]}})
    life.make_hero_life(object(), bundle, [{"id": "hedgehog", "kind": "hedgehog", "radius_m": .16}])
    assert np.all(np.asarray(body.scale) <= .16 / .224)
    assert np.all(np.asarray(body.scale) > .55)
