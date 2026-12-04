import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from render_product import make_edit


def test_edit_compresses_travel_but_preserves_key_waits_and_dock_speed():
    stage = {"work_start_s":19., "primary_stop_s":298., "inner_start_s":329.,
             "trim_start_s":395., "return_start_s":461., "undock_s":2.35,
             "deferral":{"time_s":72.},
             "docking":{"corridor_start_s":485., "reveal_start_s":494.}}
    sections = make_edit(stage,dog=(22.,27.),hedge=(66.,77.),frames=15190)
    assert sections[0].source_first == 0 and sections[-1].source_stop == 15190
    assert all(a.source_stop == b.source_first for a,b in zip(sections,sections[1:]))
    assert 150*30 <= sum(row.output_frames for row in sections) <= 190*30
    for title in ("小狗横穿","刺猬停留与改道","低速对接","结尾全景"):
        item = next(x for x in sections if x.title == title)
        assert item.output_frames == item.source_stop - item.source_first
