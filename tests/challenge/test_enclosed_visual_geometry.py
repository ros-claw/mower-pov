import numpy as np

from mower_pov.rendering import blender_enclosed as yard
from mower_pov.cases.regions import polygon_mask


def test_stone_edging_runs_on_the_paving_side(monkeypatch):
    lawn = np.array([[-2.4, -1.1], [2.4, -1.1], [2.4, 1.1], [-2.4, 1.1]])
    generated = []
    monkeypatch.setattr(yard, "material", lambda *args, **kwargs: object())
    monkeypatch.setattr(yard, "mesh_object", lambda bpy, name, xyz, faces, mat:
                        generated.append((name, np.asarray(xyz), faces)))

    yard.make_stone_edging(object(), lawn, 0.)

    assert {name for name, _, _ in generated} == {"Honed granite edging", "Shadow at the stone joint"}
    for _, points, faces in generated:
        assert len(faces) == 4
        assert np.all(points[:, 2] <= .004)
        centers = np.array([points[list(face), :2].mean(axis=0) for face in faces])
        assert not polygon_mask(centers, lawn).any()


def test_toy_dump_truck_mesh_matches_registered_static_footprint(monkeypatch):
    footprint = np.array([[.63, -.42], [.96, -.42], [.96, -.14], [.63, -.14]])
    component_bounds = []
    names = []
    monkeypatch.setattr(yard, "material", lambda *args, **kwargs: object())

    def box(bpy, name, center, size, *args):
        names.append(name)
        radius = np.array(size[:2]) / 2
        component_bounds.extend((np.asarray(center[:2]) - radius, np.asarray(center[:2]) + radius))

    def tube(bpy, name, start, stop, r0, r1, *args):
        names.append(name)
        for endpoint in (start, stop):
            component_bounds.extend([(endpoint[0] - max(r0, r1), endpoint[1]),
                                     (endpoint[0] + max(r0, r1), endpoint[1])])

    monkeypatch.setattr(yard, "box", box)
    monkeypatch.setattr(yard, "tube", tube)
    yard.make_toy_truck(object(), footprint, 0., object(), object())

    assert names.count("Toy dump truck rubber wheel") == 4
    assert "Toy dump truck front windshield" in names
    assert polygon_mask(np.array(component_bounds), footprint).all()
