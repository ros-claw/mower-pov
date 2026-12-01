from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases import dynamic
from mower_pov.cases.hero import run_hero
from mower_pov.cases.schema_v2 import load_hero_spec

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"


def _hero(filename):
    return load_hero_spec(SCENARIOS / "hero-video-v1" / (filename + ".json"))


def test_camera_installation_offset_cannot_change_the_cut_history():
    case = _hero("H01-edge-flush")
    a, b = run_hero(case).trace, run_hero(replace(case, camera_forward_m=.31)).trace
    assert a.config.camera != b.config.camera
    np.testing.assert_array_equal(a.cut_state.t_first_cut_s, b.cut_state.t_first_cut_s)
    np.testing.assert_array_equal(a.cut_state.root_first_cut_s, b.cut_state.root_first_cut_s)


def test_missing_effective_response_to_second_ball_entry_fails(monkeypatch):
    original = dynamic.replay_dynamic

    def omit_second_response(spec, nominal, **options):
        replay = original(spec, nominal, **options)
        time = next(event.time_s for event in replay.events if event.event_id == "roll-two"
                    and event.kind == "triggered")
        altered = replay.mode.copy()
        altered[(replay.motion.time_s >= time) & (altered == "BRAKE")] = "MOW"
        return replace(replay, mode=altered)

    monkeypatch.setattr(dynamic, "replay_dynamic", omit_second_response)
    episode = run_hero(_hero("H08-coverage-recovery"))
    assert not episode.verdict.passed
    assert any(check.name == "each_ball_entry_has_its_own_yield" and check.status == "FAIL"
               for check in episode.verdict.assertions)


def test_actor_completion_cannot_be_deleted_from_the_replay(monkeypatch):
    original = dynamic.replay_dynamic

    def omit_completion(spec, nominal, **options):
        replay = original(spec, nominal, **options)
        return replace(replay, events=tuple(event for event in replay.events if event.kind != "completed"))

    monkeypatch.setattr(dynamic, "replay_dynamic", omit_completion)
    episode = run_hero(_hero("H06-dog-yield"))
    assert any(check.name == "registered_actor_events_observed" and check.status == "FAIL"
               for check in episode.verdict.assertions)
