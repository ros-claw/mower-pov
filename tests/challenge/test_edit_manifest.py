from dataclasses import replace

import pytest

from mower_pov.cases.edit_manifest import ClipSpec, EpisodeMedia, validate_edit


def _timeline():
    episodes = {}
    clips = []
    cursor = 0
    for section, count in (("intro",120), ("H01",420), ("H02",480), ("H03",360), ("H04",360),
                           ("H05",240), ("H05",120), ("H06",480), ("H07",360),
                           ("H08",360), ("H08",360), ("verification",180)):
        case = ("H01-main" if section == "intro" else "H08-main" if section == "verification"
                else "H05-reject" if section == "H05" and count == 120 else section + "-main")
        role = "SAFE_REJECTION" if case.endswith("reject") else "COMPLETED"
        digest = str(len(episodes) % 10) * 64
        record = episodes.setdefault(case, EpisodeMedia(case, digest, 3000, role))
        first = (120 if section == "H01" else 600 if section == "H08" and cursor > 2940 else
                 record.frame_count - 1 if section == "verification" else 0)
        view = "verification" if section == "verification" else "onboard"
        label = ("Separate variant 0.48 m" if role == "SAFE_REJECTION"
                 else "T+12.00 s → T+20.00 s" if section == "H08" and first else "")
        clips.append(ClipSpec(section, case, record.state_id, first, first+(1 if view == "verification" else count),
                              cursor, cursor+count, view, label))
        cursor += count
    return clips, episodes


def test_cutlist_enforces_source_and_exact_128_second_duration():
    clips, episodes = _timeline()
    assert validate_edit(clips, episodes).frame_count == 3840
    clips[3] = replace(clips[3], timeline_first=clips[3].timeline_first + 1)
    with pytest.raises(ValueError, match="timeline"):
        validate_edit(clips, episodes)


def test_missing_temporal_and_variant_labels_are_rejected():
    clips, episodes = _timeline()
    for index, term in ((6, "variant"), (10, "jump")):
        broken = list(clips)
        broken[index] = replace(broken[index], label="")
        with pytest.raises(ValueError, match=term):
            validate_edit(broken, episodes)


def test_combined_task_cannot_swap_state_in_an_excerpt_or_overview():
    clips, episodes = _timeline()
    new = EpisodeMedia("H08-alt", "f" * 64, 4000, "COMPLETED")
    episodes[new.case_id] = new
    for index in (10, 11):
        broken = list(clips)
        broken[index] = replace(broken[index], case_id=new.case_id, state_id=new.state_id)
        with pytest.raises(ValueError, match="same H08"):
            validate_edit(broken, episodes)
